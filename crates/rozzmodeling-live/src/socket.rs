use super::{Auth, Batch, Edit, Peer, Reject, Request, State, MAX_BATCH_BYTES, MAX_EDIT_BYTES};
use serde_json::{json, Value};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::thread;
use std::time::{Duration, Instant};
use tungstenite::protocol::WebSocketConfig;
use tungstenite::{accept_with_config, Message};

const HEADER_BYTES: usize = 4096;
const MAX_CONNECTIONS: usize = 4;
const IO_SLICE: Duration = Duration::from_millis(75);
const HEADER_DEADLINE: Duration = Duration::from_millis(800);

pub(super) fn start(listener: TcpListener, peer: Peer, auth: Auth) -> io::Result<()> {
    listener.set_nonblocking(true)?;
    let auth = Arc::new(auth);
    let count = Arc::new(AtomicUsize::new(0));
    thread::Builder::new()
        .name("rozz-loopback-listener".into())
        .spawn(move || {
            while peer.active() {
                match listener.accept() {
                    Ok((socket, from)) if from.ip().is_loopback() => {
                        if let Some(permit) = Permit::acquire(&count) {
                            let peer = peer.clone();
                            let auth = Arc::clone(&auth);
                            let _ = thread::Builder::new()
                                .name("rozz-loopback-session".into())
                                .spawn(move || {
                                    let _permit = permit;
                                    let _ = session(socket, &peer, &auth);
                                });
                        } else {
                            thread::sleep(Duration::from_millis(5));
                        }
                    }
                    Ok(_) => {}
                    Err(why) if why.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(20));
                    }
                    Err(why) if why.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
        })?;
    Ok(())
}

struct Permit(Arc<AtomicUsize>);

impl Permit {
    fn acquire(count: &Arc<AtomicUsize>) -> Option<Self> {
        let mut current = count.load(Ordering::Acquire);
        while current < MAX_CONNECTIONS {
            match count.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self(Arc::clone(count))),
                Err(observed) => current = observed,
            }
        }
        None
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

fn one<'a>(headers: &[httparse::Header<'a>], name: &str) -> Result<Option<&'a [u8]>, ()> {
    let mut matching = headers.iter().filter(|h| h.name.eq_ignore_ascii_case(name));
    match (matching.next(), matching.next()) {
        (Some(header), None) => Ok(Some(header.value)),
        (None, None) => Ok(None),
        _ => Err(()),
    }
}

enum Action {
    State,
    Edit(usize, bool),
    WebSocket,
}

fn request(data: &[u8], peer: &Peer, auth: &Auth) -> Result<Option<(usize, Action)>, u16> {
    let mut headers = [httparse::EMPTY_HEADER; 32];
    let mut req = httparse::Request::new(&mut headers);
    let used = match req.parse(data).map_err(|_| 400u16)? {
        httparse::Status::Partial => return Ok(None),
        httparse::Status::Complete(bytes) => bytes,
    };
    let get = |name| one(req.headers, name).map_err(|_| 403u16);
    if req.version != Some(1)
        || get("Host")? != Some(format!("127.0.0.1:{}", peer.port().expect("loopback")).as_bytes())
        || req.headers.iter().any(|header| {
            header.name.eq_ignore_ascii_case("Origin")
                || header.name.eq_ignore_ascii_case("Referer")
                || header
                    .name
                    .get(..10)
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("Sec-Fetch-"))
                || header
                    .name
                    .get(..15)
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("Access-Control-"))
        })
    {
        return Err(403);
    }
    if !get("Authorization")?.is_some_and(|value| auth.accepts(value)) {
        return Err(401);
    }
    if get("Transfer-Encoding")?.is_some() || get("Expect")?.is_some() {
        return Err(400);
    }
    let length = get("Content-Length")?;
    let allow_no_body = || length.is_none() || length == Some(b"0");
    let action = match (req.method, req.path) {
        (Some("GET"), Some("/state")) if allow_no_body() && used == data.len() => Action::State,
        (Some("GET"), Some("/events")) if allow_no_body() && used == data.len() => {
            if get("Sec-WebSocket-Extensions")?.is_some()
                || get("Sec-WebSocket-Protocol")?.is_some()
            {
                return Err(400);
            }
            Action::WebSocket
        }
        (Some("POST"), Some(path @ ("/commands" | "/material/roughness"))) => {
            let batch = path == "/commands";
            let size = length
                .filter(|bytes| {
                    !bytes.is_empty()
                        && bytes.len() <= 5
                        && bytes[0] != b'0'
                        && bytes.iter().all(u8::is_ascii_digit)
                })
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| {
                    n <= if batch {
                        MAX_BATCH_BYTES
                    } else {
                        MAX_EDIT_BYTES
                    }
                })
                .ok_or(400u16)?;
            if get("Content-Type")? != Some(b"application/json") || data.len() > used + size {
                return Err(400);
            }
            Action::Edit(size, batch)
        }
        _ => return Err(404),
    };
    Ok(Some((used, action)))
}

fn session(mut stream: TcpStream, peer: &Peer, auth: &Auth) -> io::Result<()> {
    stream.set_read_timeout(Some(IO_SLICE))?;
    stream.set_write_timeout(Some(IO_SLICE))?;
    let deadline = Instant::now() + HEADER_DEADLINE;
    let mut bytes = [0; HEADER_BYTES];
    let mut count = 0;
    while count < HEADER_BYTES && peer.active() && Instant::now() < deadline {
        match stream.read(&mut bytes[count..]) {
            Ok(0) => return Ok(()),
            Ok(n) => count += n,
            Err(why) if would_wait(&why) => continue,
            Err(why) => return Err(why),
        }
        match request(&bytes[..count], peer, auth) {
            Ok(None) => continue,
            Err(code) => return respond(&mut stream, code, denied(code)),
            Ok(Some((_, Action::State))) => {
                return respond(&mut stream, 200, json!({"ok":true,"state":peer.state()}));
            }
            Ok(Some((used, Action::WebSocket))) => {
                return websocket(stream, bytes[..used].to_vec(), peer);
            }
            Ok(Some((used, Action::Edit(size, batch)))) => {
                let mut body = vec![0; size];
                let mut have = count - used;
                body[..have].copy_from_slice(&bytes[used..count]);
                while have < size && peer.active() && Instant::now() < deadline {
                    match stream.read(&mut body[have..size]) {
                        Ok(0) => return Ok(()),
                        Ok(n) => have += n,
                        Err(why) if would_wait(&why) => {}
                        Err(why) => return Err(why),
                    }
                }
                if have != size {
                    return respond(&mut stream, 400, denied(400));
                }
                let result = if batch {
                    Batch::parse(&body).map(Request::Commands)
                } else {
                    Edit::parse(&body).map(Request::Roughness)
                }
                .and_then(|req| peer.apply_request(req));
                let code = result.as_ref().map_or_else(|why| why.status(), |_| 200);
                return respond(&mut stream, code, outcome(result));
            }
        }
    }
    respond(&mut stream, 400, denied(400))
}

fn denied(code: u16) -> Value {
    json!({"ok":false,"error": match code {
        401 => "editor_auth_required",
        403 => "editor_local_client_required",
        404 => "editor_route_not_found",
        _ => "editor_bad_http_request",
    }})
}

fn outcome(result: Result<State, Reject>) -> Value {
    match result {
        Ok(state) => json!({"ok":true,"state":state}),
        Err(why) => json!({"ok":false,"error":why.code()}),
    }
}

fn respond(stream: &mut TcpStream, code: u16, body: Value) -> io::Result<()> {
    let reason = match code {
        200 => "OK",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        503 => "Unavailable",
        504 => "Gateway Timeout",
        _ => "Bad Request",
    };
    let text = body.to_string();
    write!(
        stream,
        "HTTP/1.1 {code} {reason}\r\nConnection: close\r\nCache-Control: no-store\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{text}",
        text.len(),
    )
}

fn would_wait(why: &io::Error) -> bool {
    matches!(
        why.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
    )
}

// httparse admitted the complete bounded request. Replay only those same
// bytes through the established WebSocket library, whose framing and masking
// validation remain enabled. No unrestricted second HTTP header read.
struct Replay {
    prefix: io::Cursor<Vec<u8>>,
    stream: TcpStream,
}

impl Read for Replay {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        match self.prefix.read(b)? {
            0 => self.stream.read(b),
            n => Ok(n),
        }
    }
}

impl Write for Replay {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.stream.write(b)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

fn websocket(stream: TcpStream, prefix: Vec<u8>, peer: &Peer) -> io::Result<()> {
    let config = WebSocketConfig::default()
        .read_buffer_size(4096)
        .write_buffer_size(4096)
        .max_write_buffer_size(8192)
        .max_message_size(Some(MAX_BATCH_BYTES))
        .max_frame_size(Some(MAX_BATCH_BYTES));
    let raw = Replay {
        prefix: io::Cursor::new(prefix),
        stream,
    };
    let mut socket = accept_with_config(raw, Some(config))
        .map_err(|_| io::Error::other("local WebSocket handshake rejected"))?;
    let mut prior = 0;
    while peer.active() {
        if let Some(state) = peer.state_after(prior) {
            prior = state.revision;
            socket
                .send(Message::Text(
                    json!({"type":"state","state":state}).to_string().into(),
                ))
                .map_err(io::Error::other)?;
        }
        match socket.read() {
            Ok(Message::Text(text)) => {
                let result =
                    Request::parse_wire(text.as_bytes()).and_then(|req| peer.apply_request(req));
                let mut body = outcome(result);
                body["type"] = json!("result");
                socket
                    .send(Message::Text(body.to_string().into()))
                    .map_err(io::Error::other)?;
            }
            Ok(Message::Ping(_)) => socket.flush().map_err(io::Error::other)?,
            Ok(Message::Pong(_)) => {}
            Err(tungstenite::Error::Io(why)) if would_wait(&why) => {}
            _ => break,
        }
    }
    Ok(())
}
