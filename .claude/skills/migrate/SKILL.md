---
name: migrate
description: Do the next task of the bfm-data/bfm-model -> bfm-mosaic migration, following docs/migration/PLAN.md.
disable-model-invocation: true
argument-hint: [task-id]
---

Do one migration task. Task: $ARGUMENTS (if empty, take "Next task" from docs/migration/STATUS.md).

1. Read docs/migration/PLAN.md and docs/migration/STATUS.md. If STATUS says "Waiting on user: yes", ask me whether that has happened before doing anything else.
2. Check that the task is the next unchecked one. If I named a different one, ask me before going out of order.
3. Read the relevant files in `reference/` and in this repo.
4. Write a short plan for this task: files you will create or change, how the gate will be checked, and any doubts. Then ask me to approve it with AskUserQuestion. Put any plan doubts in the same question set (at most 4 questions).
5. Implement. Stop and ask whenever one of the "When to stop and ask me" triggers in CLAUDE.md fires; don't keep going on a guess.
6. Run the gate named in PLAN.md. If it needs a GPU or raw data you don't have, give me one script to run, set "Waiting on user: yes" in STATUS.md, and stop.
7. When the gate passes: tick the task in PLAN.md, update STATUS.md (Current, Gate results, Task log, any new Decisions), and commit with `migration <task id>: <what>`.
8. Stop. Tell me in two or three lines what was done and what the next task is. Don't start the next task.
