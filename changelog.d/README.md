# Release-notes fragments

Every change that affects a user of einheit adds one fragment to this directory. At a release, the
fragments are collected into the [release notes](https://docs.einheit.tech/release-notes/)
and deleted. The release notes are also the body of the GitHub release.

## Write a fragment

```sh
uvx scriv create
```

This creates `changelog.d/<date>_<branch>.md` with one section per category. Keep the section that
fits, write one bullet per change, and delete the other sections. Commit the file with the change.

| Category | Use it for |
|---|---|
| Upgrading | a change that can break an existing command line, settings file, script or program: a rename, a removal, a changed meaning, an input now refused. Say what changed and what to do. It is listed only here, not again under Changed or Removed |
| Added | a new setting, command, function, file-format feature or platform |
| Changed | a different default, output, behaviour or requirement |
| Performance | a change that makes a solve faster or use less memory |
| Fixed | a wrong result, a crash or an error that is now corrected |
| Deprecated | something that still works and will be removed |
| Removed | something that no longer exists and that no user can have relied on; anything a user could be using goes under Upgrading |

A bullet says what changed for the user, in one or two sentences:

```markdown
### Fixed

- `einheit mip` no longer reports a model with an empty objective row as infeasible.
```

A breaking change says what to do:

```markdown
### Upgrading

- `--racers` counts only the threads that search the tree. Use `--workers N` where you passed
  `--racers N` for N threads in all.
```

## When a change needs no fragment

A change that a user cannot observe, such as a refactor, a test or a comment, needs no fragment.
State this in a commit message of the pull request with the trailer `Changelog: none`.
