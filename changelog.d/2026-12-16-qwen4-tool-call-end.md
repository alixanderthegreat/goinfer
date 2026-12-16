- **A tool call quoted inside a Qwen 4 argument is no longer run.** A `<tool_call>` block now ends where its call does, not at the
  first `</tool_call>`: a file being written that contained `<tool_call>` text used to lose the write and give the quoted calls
  instead. A JSON call whose arguments are not an object, or with text after it, gives no call.
