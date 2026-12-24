# Changelog

## 0.4.7

- Without a network, or while the service does not answer, KohakuTerrarium 3.0
  shows that it waits, with "try now" and "stop trying". Claude Code itself asks
  again twice instead of ten times without a word. `CLAUDE_CODE_MAX_RETRIES` in
  your environment still decides, and nothing changes with KohakuTerrarium 2.2.
- Leaving or stopping during an answer ends the Claude Code process at once.
  Before, it took five seconds.
- An answer whose connection broke in the middle is finished. Before, the half
  answer counted as the whole one.
- A system prompt that replaces the former one entirely begins the conversation
  with Claude Code anew, so that nothing of the old one stays beside it.
- The creature no longer takes the package's own folder for its working folder.
  Claude Code names that folder in a note it adds to every conversation, and the
  Agent SDK has no option for it. So the system prompt now ends with a short
  text of this package that says whose folder it is.
  A conversation saved by an earlier version is read from the start once.
- What Claude Code writes to stderr goes to KohakuTerrarium's log and no longer
  over the terminal.

## 0.4.6

- The model follows a system prompt that changes during a conversation. Before,
  it went on with the first one: a creature that joined a team, a plugin that was
  switched on or a record that changed did not reach it.
- A change does not throw the prompt cache away: the changed sections come with
  the next message, once. The prompt itself is renewed after a compaction, with
  another model, and when a new tool joins the list.
- A tool that is switched off stays in the cached list and the model is told not
  to call it. KohakuTerrarium refuses the call in any case.
- A conversation saved by an earlier version is read from the start once, at its
  first step with this version.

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
