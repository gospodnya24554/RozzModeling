use super::*;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpStream};
use std::time::{Duration, Instant};
use tungstenite::client::IntoClientRequest;
use tungstenite::{client, Message};

const TEST_KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const WRONG_KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdee";

fn initial() -> State {
    State {
        revision: 1,
        dirty: false,
        editable: true,
        objects: vec![Material {
            id: "shape".into(),
            roughness: 0.25,
        }],
    }
}

fn patch(revision: u64, value: f32) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "revision":revision.to_string(), "object_id":"shape", "roughness":value,
    }))
    .unwrap()
}

fn simulate_owner(owner: &Live, dirty: bool) {
    let end = Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(ticket) = owner.take() {
            if dirty {
                ticket.finish(Err(Reject::Dirty));
            } else {
                let Request::Roughness(edit) = ticket.request() else {
                    panic!("expected roughness")
                };
                let mut next = owner.peer().state();
                assert_eq!(edit.object_id, "shape");
                assert_eq!(edit.revision, next.revision);
                next.revision += 1;
                next.dirty = true;
                next.objects[0].roughness = edit.roughness;
                owner.publish(next.clone());
                ticket.finish(Ok(next));
            }
            return;
        }
        assert!(
            Instant::now() < end,
            "no queued edit before the test deadline"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn tcp(port: u16) -> TcpStream {
    let stream = TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    stream
}

fn http(
    port: u16,
    method: &str,
    path: &str,
    header: &str,
    body: &[u8],
) -> (u16, serde_json::Value) {
    let mut stream = tcp(port);
    let framing = if method == "POST" {
        format!(
            "Content-Length: {}\r\nContent-Type: application/json\r\n",
            body.len()
        )
    } else {
        String::new()
    };
    write!(
        &mut stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{header}{framing}\r\n",
    )
    .unwrap();
    stream.write_all(body).unwrap();
    let mut bytes = vec![];
    stream.read_to_end(&mut bytes).unwrap();
    let response = String::from_utf8(bytes).unwrap();
    let (meta, data) = response.split_once("\r\n\r\n").unwrap();
    assert!(!meta.to_ascii_lowercase().contains("access-control-allow"));
    assert!(!response.contains(TEST_KEY));
    let code = meta
        .split_ascii_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (code, serde_json::from_str(data).unwrap())
}

#[test]
fn no_default_listener_and_only_bounded_material_requests() {
    let bridge = Live::start(initial(), None).unwrap();
    assert_eq!(bridge.peer().port(), None);
    assert_eq!(bridge.peer().state().revision, 1);
    assert_eq!(Edit::parse(&patch(1, 0.625)).unwrap().roughness, 0.625);
    for invalid in [
        &b"{\"revision\":\"01\",\"object_id\":\"shape\",\"roughness\":0.5}"[..],
        &b"{\"revision\":\"1\",\"object_id\":\"shape\",\"roughness\":0.5,\"path\":\"no\"}"[..],
        &b"{\"revision\":\"1\",\"object_id\":\"shape\",\"roughness\":0.039999999}"[..],
        &b"{\"revision\":\"1\",\"object_id\":\"shape\",\"roughness\":0.4,\"roughness\":0.8}"[..],
    ] {
        assert_eq!(Edit::parse(invalid), Err(Reject::Invalid));
    }
}

#[test]
fn authenticated_rest_and_real_ws_share_one_committed_revision() {
    let bridge = Live::start(initial(), Some(Auth::parse(TEST_KEY).unwrap())).unwrap();
    let port = bridge.peer().port().unwrap();
    let auth = format!("Authorization: Bearer {TEST_KEY}\r\n");
    assert_eq!(http(port, "GET", "/state", "", b"").0, 401);
    assert_eq!(
        http(
            port,
            "GET",
            "/state",
            &format!("Authorization: Bearer {WRONG_KEY}\r\n"),
            b""
        )
        .0,
        401
    );
    assert_eq!(
        http(
            port,
            "GET",
            "/state",
            &format!("{auth}Origin: https://example.invalid\r\n"),
            b""
        )
        .0,
        403
    );
    assert_eq!(
        http(
            port,
            "GET",
            "/state",
            &format!("{auth}Host: example.invalid\r\n"),
            b""
        )
        .0,
        403
    );
    assert_eq!(
        http(port, "GET", "/state", &auth, b"").1["state"]["revision"],
        "1"
    );

    let url = format!("ws://127.0.0.1:{port}/events");
    let mut request = url.into_client_request().unwrap();
    request.headers_mut().insert(
        "authorization",
        format!("Bearer {TEST_KEY}").parse().unwrap(),
    );
    let (mut socket, _) = client(request, tcp(port)).unwrap();
    let opening: serde_json::Value =
        serde_json::from_str(socket.read().unwrap().to_text().unwrap()).unwrap();
    assert_eq!(opening["type"], "state");
    assert_eq!(opening["state"]["revision"], "1");

    std::thread::scope(|scope| {
        let handle =
            scope.spawn(|| http(port, "POST", "/material/roughness", &auth, &patch(1, 0.625)));
        simulate_owner(&bridge, false);
        let (code, reply) = handle.join().unwrap();
        assert_eq!(code, 200);
        assert_eq!(reply["state"]["objects"][0]["roughness"], 0.625);
    });
    let event: serde_json::Value =
        serde_json::from_str(socket.read().unwrap().to_text().unwrap()).unwrap();
    assert_eq!(event["type"], "state");
    assert_eq!(event["state"]["revision"], "2");
    assert_eq!(
        http(port, "POST", "/material/roughness", &auth, &patch(1, 0.7)).0,
        409
    );

    socket
        .send(Message::Text(
            String::from_utf8(patch(2, 0.5)).unwrap().into(),
        ))
        .unwrap();
    simulate_owner(&bridge, false);
    let reply: serde_json::Value =
        serde_json::from_str(socket.read().unwrap().to_text().unwrap()).unwrap();
    assert_eq!(reply["type"], "result");
    assert_eq!(reply["state"]["revision"], "3");
    assert_eq!(reply["state"]["objects"][0]["roughness"], 0.5);

    std::thread::scope(|scope| {
        let handle =
            scope.spawn(|| http(port, "POST", "/material/roughness", &auth, &patch(3, 0.75)));
        simulate_owner(&bridge, true);
        let (code, result) = handle.join().unwrap();
        assert_eq!(code, 409);
        assert_eq!(result["error"], "editor_dirty");
    });
    assert_eq!(bridge.peer().state().revision, 3);
}

#[test]
fn expired_pending_proposal_cannot_commit_late() {
    let owner = Live::start(initial(), None).unwrap();
    let answer = owner.peer().apply(Edit::parse(&patch(1, 0.625)).unwrap());
    assert_eq!(answer, Err(Reject::Timeout));
    assert!(owner.take().is_none());
    assert_eq!(owner.peer().state(), initial());
}

#[test]
fn batches_preserve_native_json_and_project_order_without_exposing_paths() {
    let full = Batch::parse(br#"{"commands":[{"op":"load_project"},{"op":"delete_object","id":"one"},{"id":"two","op":"delete_object"}],"revision":"41"}"#).unwrap();
    assert!(full.load && !full.save);
    assert_eq!(full.revision, 41);
    assert_eq!(
        full.scene.unwrap(),
        r#"{"version":1,"commands":[{"op":"delete_object","id":"one"},{"id":"two","op":"delete_object"}]}"#
    );
    for cmds in [
        r#"[]"#,
        r#"[["delete_object","id"]]"#,
        r#"[{"op":"load_project","path":"anything"}]"#,
        r#"[{"op":"save_project","op":"save_project"}]"#,
        r#"[{"op":"save_project"},{"op":"delete_object","id":"x"}]"#,
        r#"[{"op":"load_project"},{"op":"load_project"}]"#,
        r#"[{"op":"run_script"}]"#,
    ] {
        let text = format!(r#"{{"revision":"1","commands":{cmds}}}"#);
        assert_eq!(
            Batch::parse(text.as_bytes()),
            Err(Reject::Invalid),
            "{text}"
        );
    }
}

#[test]
fn http_and_websocket_accept_the_same_real_batch_including_a_larger_body() {
    let owner = Live::start(initial(), Some(Auth::parse(TEST_KEY).unwrap())).unwrap();
    let port = owner.peer().port().unwrap();
    let auth = format!("Authorization: Bearer {TEST_KEY}\r\n");
    let edits=(0..23).map(|i|serde_json::json!({"op":"delete_object","id":format!("object_{i:02}_including_a_descriptive_long_identifier")})).collect::<Vec<_>>();
    let payload = |n: u64| {
        serde_json::to_string(&serde_json::json!({"revision":n.to_string(),"commands":edits}))
            .unwrap()
    };
    let check = |revision: u64| {
        let start = Instant::now();
        loop {
            if let Some(ticket) = owner.take() {
                let Request::Commands(batch) = ticket.request() else {
                    panic!("received a roughness patch")
                };
                assert_eq!(batch.revision, revision);
                let actual: serde_json::Value =
                    serde_json::from_str(batch.scene.as_ref().unwrap()).unwrap();
                assert_eq!(actual["commands"], serde_json::json!(edits));
                let mut next = owner.peer().state();
                next.revision += 1;
                owner.publish(next.clone());
                ticket.finish(Ok(next));
                return;
            }
            assert!(start.elapsed() < Duration::from_secs(2));
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    assert!(payload(1).len() > 1024);
    std::thread::scope(|scope| {
        let work = scope.spawn(|| http(port, "POST", "/commands", &auth, payload(1).as_bytes()));
        check(1);
        assert_eq!(work.join().unwrap().1["state"]["revision"], "2");
    });
    let mut req = format!("ws://127.0.0.1:{port}/events")
        .into_client_request()
        .unwrap();
    req.headers_mut().insert(
        "authorization",
        format!("Bearer {TEST_KEY}").parse().unwrap(),
    );
    let (mut socket, _) = client(req, tcp(port)).unwrap();
    let hello: serde_json::Value =
        serde_json::from_str(socket.read().unwrap().to_text().unwrap()).unwrap();
    assert_eq!(hello["state"]["revision"], "2");
    socket.send(Message::Text(payload(2).into())).unwrap();
    check(2);
    let response: serde_json::Value =
        serde_json::from_str(socket.read().unwrap().to_text().unwrap()).unwrap();
    assert_eq!(response["type"], "result");
    assert_eq!(response["state"]["revision"], "3");
    assert_eq!(
        http(port, "POST", "/commands", &auth, payload(1).as_bytes()).0,
        409
    );
}
