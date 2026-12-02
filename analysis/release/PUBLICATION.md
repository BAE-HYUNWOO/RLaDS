# Publication checklist

1. Stop experiment writers and keep the existing project and `.git` intact.
2. Run `PYTHONPATH=src python -m pytest tests/ -q` and frozen replay. Check the
   final audit ZIP and report; do not equate a successful ZIP with scientific validity.
3. Review GitHub visibility, licenses, secrets, source and staged diff. The
   original notebooks are output-cleared for publication; local executed copies
   are retained by the installer. Do not stage all of the project with `git add -A`.

```sh
# Run from the existing project root, after installing the release.
git status --short
git add -- .gitignore README.md pyproject.toml src scripts configs prompts analysis tests notebooks
git diff --cached --stat
git diff --cached --check
git diff --cached --name-only
# Inspect the actual diff and credentials before committing.
git diff --cached
# Only after review:
# git commit -m 'Consolidate frozen Qwen reference and notebook workflow'
# git push origin HEAD
```

4. Authenticate HF using the existing local login (do not paste credentials in
   notebooks or command logs). The following is read-only remotely; it writes
   a local JSON and standalone SQLite backups outside the project. SQLite must
   be backed up consistently, not copied without its WAL. Hashing representations
   reads all shard bytes, but does not load tensors or run inference. The local
   inventory is not a proof of upload until remote SHA comparison succeeds.

```sh
python scripts/release_inventory.py --remote --snapshot-sqlite \
  --out /root/autodl-tmp/RLaDS_Release_Inventory.json
python scripts/publish_hf.py /root/autodl-tmp/RLaDS_Release_Inventory.json
```

Review NEW/DIFFERENT, remote-only paths, excluded files, and redistribution rights
before applying. Interrupted experimental checkpoints are retained as evidence,
not counted as complete. The inventory includes selected model's entire results
and private evidence directories, plus the final audit archive when available.
Do not publish these to a public repository without dataset license review.
To upload reviewed files explicitly:

```sh
python scripts/publish_hf.py /root/autodl-tmp/RLaDS_Release_Inventory.json \
  --execute --confirm-private-data-rights
```

Remote revisions are pinned; uploads are additive/replacement-only, no deletions.
The operation may commit one repository before another fails. Regenerate the
inventory to resume; never force push or assume both succeeded. Post-upload
verification requires matching LFS SHA256 or Git blob SHA1, not merely counts or
sizes. Local activation cleanup is intentionally not automated. Check that every
required shard and registry matches the remote revision and that restoration has
been tested before removing any local files.

Existing activation remote paths are detected from shard filenames before
planning uploads; conflicting layouts stop the inventory. If remote filenames
are not in one of the recognized layouts, inspect the remote inventory before
committing. The final Qwen audit status is read from the actual archive;
publication requires PASS or PASS_WITH_LIMITATIONS. The latter still requires
manual review of missing metrics and scientific claims.
