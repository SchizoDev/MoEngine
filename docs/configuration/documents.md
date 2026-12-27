# Documents and attachments

The native HTTP server accepts text and image content parts in message content arrays. It does not parse PDF or Office
files, select page ranges, or fetch `file_url` documents.

## Inline text documents

Use `input_file` or `file` with an inline `file_data` data URI. The data URI must contain a supported text MIME type:
`text/*`, `application/json`, `application/xml`, `application/x-yaml`, or `application/javascript`. Base64 and non-base64
data URIs are accepted. The decoded text is inserted into the prompt; it is not parsed into pages, slides, tables, or
citations.

Chat Completions example:

```json
{
  "model": "nemochonk",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Summarize this note:"},
        {"type": "input_file", "file_data": "data:text/plain;base64,SGVsbG8gZG9j"}
      ]
    }
  ]
}
```

The Chat Completions `file` form also accepts `file.file_data`. On the Responses API, put the same parts inside a
message's `content` array. A top-level Responses `input_file` item and `file_url` are not supported.

## Images

Image parts use `image_url` or `input_image` with one of these sources:

- a `data:` URI containing PNG, JPEG, WebP, or GIF bytes;
- a public HTTP(S) URL, fetched with SSRF protection and no redirect following;
- a local path under the server's configured `image-dir` (PNG, JPEG, WebP, or GIF extension).

Local paths require `image-dir`; remote private, loopback, link-local, and other non-public addresses are refused. Image
encoding depends on the selected model and vision mode. See [image sources](image-sources.md).

## Unsupported forms and refusals

The native parser refuses PDF, Word, PowerPoint, Excel, page ranges, `pages`, `file_url`, `file_id`, video parts, and
unsupported MIME types. It also refuses missing inline `file_data`, malformed data URIs, paths outside `image-dir`, and
unsafe remote URLs. These are request errors, not silently ignored attachments. The server does not keep a document
library or produce citations.
