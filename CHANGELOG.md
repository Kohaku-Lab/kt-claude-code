# Changelog

## 0.4.5

- Opus 5.6 and Sonnet 5.6 are among the ready models
  (`claude-code-opus-5.6`, `claude-code-sonnet-5.6`).

## 0.4.4

- A message with a picture goes to the running Claude Code process, like text.
  Before, every picture started a new process. Pictures are held to 2000 px a
  side.
- A conversation keeps one session file: a new process resumes it, and only
  what changed is written. Files are removed when KohakuTerrarium closes the
  provider, and only files of the package's own are ever removed.
- Recorded turns no longer hold a second copy of pictures and long texts, so
  KohakuTerrarium's session files stay smaller.
- The prompt cache still applies after KohakuTerrarium was closed and opened
  again. Conversations saved by earlier versions are still read.

## 0.4.3

- Every result of tool calls made together reaches the model (#5).
- A call to a tool the step does not have no longer blocks the conversation (#3).
- The CLI puts no reply of its own behind the results of calls made together.
- Runs on KohakuTerrarium 2.2 and 3.0.

## 0.4.2

- A picture over the API's 5 MB limit is compressed instead of failing every step.

## 0.4.1

- The CLI's own auto-compact is off; KohakuTerrarium compacts.

## 0.4.0

- Settings list the models of the signed-in Claude Code.
