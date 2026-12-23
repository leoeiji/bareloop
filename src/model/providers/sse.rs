//! Incremental parser for [Server-Sent Events] (`text/event-stream`).
//!
//! # The concept
//!
//! In streaming mode, providers keep a single HTTP response open and send
//! updates as UTF-8 text lines grouped into events separated by a blank line.
//! TCP chunks can split that text anywhere — in the middle of a line, a
//! `\r\n` pair, or even a multibyte UTF-8 character.
//!
//! [`SseParser`] buffers raw bytes until each complete `\n`-terminated line
//! has arrived, decodes only complete lines, ignores comments (`: ...`), and
//! returns the `data:` payload of each finished event.
//!
//! [Server-Sent Events]: https://html.spec.whatwg.org/multipage/server-sent-events.html

/// Parses SSE `data:` payloads incrementally from arbitrary byte chunks.
#[derive(Debug, Default)]
pub(super) struct SseParser {
    buffer: Vec<u8>,
    current_data: Vec<String>,
}

impl SseParser {
    /// Creates an empty parser.
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Feeds the next chunk of bytes and returns any completed event payloads.
    pub(super) fn push(&mut self, bytes: &[u8]) -> Result<Vec<String>, std::str::Utf8Error> {
        self.buffer.extend_from_slice(bytes);
        let mut events = Vec::new();

        while let Some(newline_pos) = self.buffer.iter().position(|&byte| byte == b'\n') {
            let mut line: Vec<u8> = self.buffer.drain(..=newline_pos).collect();
            line.pop(); // remove '\n'
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if let Some(event) = self.process_line(&line)? {
                events.push(event);
            }
        }

        Ok(events)
    }

    /// Flushes any trailing line or buffered event when the response hits EOF.
    ///
    /// Some OpenAI-compatible servers close the connection without a final
    /// blank line.
    pub(super) fn finish(&mut self) -> Result<Option<String>, std::str::Utf8Error> {
        if !self.buffer.is_empty() {
            let mut line = std::mem::take(&mut self.buffer);
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if let Some(event) = self.process_line(&line)? {
                return Ok(Some(event));
            }
        }
        Ok(self.dispatch_event())
    }

    fn process_line(&mut self, line: &[u8]) -> Result<Option<String>, std::str::Utf8Error> {
        if line.is_empty() {
            return Ok(self.dispatch_event());
        }
        let text = std::str::from_utf8(line)?;
        if text.starts_with(':') {
            return Ok(None);
        }
        if let Some(rest) = text.strip_prefix("data:") {
            // Per the SSE spec, strip at most one leading space after `:`.
            let data = rest.strip_prefix(' ').unwrap_or(rest);
            self.current_data.push(data.to_owned());
        }
        Ok(None)
    }

    fn dispatch_event(&mut self) -> Option<String> {
        if self.current_data.is_empty() {
            return None;
        }
        Some(std::mem::take(&mut self.current_data).join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multiple_events_in_one_chunk() {
        let mut parser = SseParser::new();
        let events = parser.push(b"data: one\n\ndata: two\n\n").unwrap();
        assert_eq!(events, vec!["one", "two"]);
        assert_eq!(parser.finish().unwrap(), None);
    }

    #[test]
    fn reassembles_events_split_across_chunks() {
        let mut parser = SseParser::new();
        assert!(parser.push(b"da").unwrap().is_empty());
        assert!(parser.push(b"ta: hel").unwrap().is_empty());
        assert!(parser.push(b"lo\n").unwrap().is_empty());
        assert_eq!(parser.push(b"\n").unwrap(), vec!["hello"]);
    }

    #[test]
    fn handles_multibyte_utf8_split_across_chunks() {
        let mut parser = SseParser::new();
        let payload = "data: olá 🚀\n\n".as_bytes();
        // Split right inside the multibyte character.
        let split = payload.iter().position(|&b| b >= 0x80).unwrap() + 1;
        assert!(parser.push(&payload[..split]).unwrap().is_empty());
        assert_eq!(parser.push(&payload[split..]).unwrap(), vec!["olá 🚀"]);
    }

    #[test]
    fn rejects_invalid_utf8_bytes() {
        let mut parser = SseParser::new();
        assert!(parser.push(b"data: \xff\xfe\n\n").is_err());
    }

    #[test]
    fn handles_crlf_line_endings_split_across_chunks() {
        let mut parser = SseParser::new();
        assert!(parser.push(b"data: hi\r").unwrap().is_empty());
        assert!(parser.push(b"\n\r").unwrap().is_empty());
        assert_eq!(parser.push(b"\n").unwrap(), vec!["hi"]);
    }

    #[test]
    fn ignores_comments_and_unknown_fields() {
        let mut parser = SseParser::new();
        let events = parser
            .push(b": keep-alive\nevent: message\nid: 1\ndata: payload\n\n")
            .unwrap();
        assert_eq!(events, vec!["payload"]);
    }

    #[test]
    fn joins_multiple_data_lines_with_newlines() {
        let mut parser = SseParser::new();
        let events = parser.push(b"data: line1\ndata: line2\n\n").unwrap();
        assert_eq!(events, vec!["line1\nline2"]);
    }

    #[test]
    fn strips_only_one_leading_space_after_colon() {
        let mut parser = SseParser::new();
        assert_eq!(
            parser.push(b"data:  indented\n\n").unwrap(),
            vec![" indented"]
        );
        assert_eq!(parser.push(b"data:tight\n\n").unwrap(), vec!["tight"]);
    }

    #[test]
    fn flushes_trailing_event_on_eof_without_blank_line() {
        let mut parser = SseParser::new();
        assert!(parser.push(b"data: last").unwrap().is_empty());
        assert_eq!(parser.finish().unwrap().as_deref(), Some("last"));
        assert_eq!(parser.finish().unwrap(), None);
    }

    #[test]
    fn ignores_repeated_blank_lines() {
        let mut parser = SseParser::new();
        let events = parser.push(b"\n\ndata: ok\n\n\n\n").unwrap();
        assert_eq!(events, vec!["ok"]);
    }
}
