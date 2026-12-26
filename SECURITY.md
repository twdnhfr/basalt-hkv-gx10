# Handling sensitive data

Basalt HKV is experimental. The example server binds to loopback. Keep the server on a trusted host.
Review Basalt's [API documentation](docs/api.md) before allowing clients to connect.

## KV archives and logs

Treat cached keys and values as sensitive model state. Each NVMe reader uses a Linux anonymous temporary
file with owner-only permissions. Set `TMPDIR` to a private directory on a trusted local SSD before
starting the server. Direct I/O provides no encryption. Closing the file releases it without guaranteeing
secure erasure. Other Basalt features can keep their own logs and conversation caches.

Use synthetic requests in public examples. Remove prompts, generated text, local paths, private hostnames,
credentials and model pack locations from logs. Keep Git bundles from private experiments out of releases.

## Dependencies

The source pins its Python dependencies in `uv.lock`. The December 2026 review found one remaining
[Pillow ImageMath advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) affecting version 13.0.0.
The reviewed Basalt code has no direct calls to ImageMath. Check current advisories before processing
untrusted images or documents.

## Reporting a concern

Use GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
if the Security tab offers it. Otherwise request a private contact channel without posting sensitive details.
Include the revision, operating system, GPU, CUDA version and affected KV reader when reporting privately.
