# Changelog

## 0.4.14

- After a compaction, and after an answer with several tool calls, Claude Code could go on
  by itself with "Continue from where you left off." and leave your message unread, so the
  answer was one to nothing. Now it answers what you wrote.

## 0.4.13

- When the service of Claude does not answer and Claude Code asks it again, the chat of
  KohakuTerrarium 3.0 says so at once, with the number of the try. Before, only the log
  knew it.

## 0.4.12

- While nothing has been answered yet, KohakuTerrarium 3.0 says that Claude is thinking or
  that the service is at work, with the time. Before, it said only that the service had the
  request and had not begun to answer.

## 0.4.11

- KohakuTerrarium 3.0 learns how long Claude Code's cache lasts: an hour within a
  subscription, else five minutes, as every answer says. With that, **Compact while
  idle** (Settings → Models) works with Claude Code too: a long conversation is
  summarized shortly before the cache runs out, so coming back uses less of the plan.

## 0.4.10

- While Claude writes a long tool call, KohakuTerrarium shows which tool it is and how
  far it is; on 3.0 also the file and the line. Before, nothing moved until the call
  was complete. `CLAUDE_CODE_ENABLE_FINE_GRAINED_TOOL_STREAMING`, which it sets for this,
  stays as you set it.

## 0.4.9

- On KohakuTerrarium 3.0 a changed system prompt takes the place of the former one, so a
  creature changed in Studio follows its new instructions at once. Before, Claude was
  told the change in a message and could go on trusting the former prompt.
- Nothing changes on KohakuTerrarium 2.x.

## 0.4.8

- An error says what is wrong and what helps. KohakuTerrarium 3.0 shows it as a
  heading with a way out: the command to sign in with, the account page when the
  plan has ended, another model, or an update of Claude Code.
- The sign-in it names is `claude auth login`, which works in any terminal. Where
  no `claude` is on the PATH, it is the CLI that came with the Agent SDK, by its path.
- A used-up limit of the plan is told apart from a server that is busy. It is no
  longer asked again at once, and KohakuTerrarium 3.0 knows when it comes back: it
  waits up to 6 hours, else it says the time.
- A refusal because of the plan no longer counts as "not signed in".
- A Claude Code that ends at once shows what it wrote. Before, the error only said
  "check stderr output".
- `kt doctor` tells a CLI that is too old from one that is not signed in, and shows
  the version of the CLI it looked at.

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
