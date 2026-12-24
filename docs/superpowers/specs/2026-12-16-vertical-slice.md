# RozzModeling 0.1 vertical slice

Build and deliver a Rust engine that exercises the full loop: a parameterized JSON scene → deterministic geometry → indexed 3D rendering → native interactive preview or headless PNG → inspect/edit the same scene through bounded JSON commands. Performance is a measured property, not a machine-specific promise.

Use an owned software rasterizer as a dependency-light baseline with a bounded target, reused working buffers, depth rejection and shadow caching. This keeps the reference usable without a graphics driver. Investigate a separately gated GPU renderer; ship it only if independently exercised. Do not couple scene generation to either renderer. Do not include model inference, OS access, or arbitrary paths in agent commands.

The demo is a small procedural island, not a claim of full world streaming or photorealistic humans. Finish the slice before enabling new surface areas. Record measured results and distinguish production-hardware validation from locally repeatable tests.
