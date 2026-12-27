# Image sources

The native HTTP server accepts images as `data:` URIs, public HTTP(S) URLs, or local paths confined to `image-dir`.
Inline text documents use the separate [documents](documents.md) rules; document URLs and paths are not supported, and
video parts are not supported.

| Source | Native behavior |
| --- | --- |
| `data:` URI | PNG, JPEG, WebP, or GIF bytes are decoded directly. |
| `http(s)` URL | Only public addresses are allowed. DNS results are checked, private/loopback/link-local addresses are refused, and redirects are not followed. Remote images are capped at 32 MiB. |
| path or `file:` URL | Requires `--image-dir`; the resolved path must remain under that directory after symlink and `..` resolution. PNG, JPEG, WebP, and GIF extensions are accepted. |

There is no `--image-url-host` or `--image-remote-only` option in the native server. Remote-image policy is fixed by the
SSRF checks above. Local files are read as the server's user, so use an API key on shared machines; a non-loopback
listener requires one anyway. The native HTTP request body limit is 32 MiB, and model-specific image limits still apply.

For containers, use `data:` URIs or configure `image-dir` for the mounted files. Do not rely on the removed Python
forwarding-header or host-allowlist behavior.
