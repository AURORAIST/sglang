"""Dataset access: corpora, downloader and trace builders.

``registry`` is the single source of truth for repo ids, local folders and
globs; ``download`` fills the dataset root; ``mixed`` builds the multi-source
replay trace and ``prepare`` the WildChat-only one.

Every builder writes a ``manifest.json`` holding the tokenizer hashes and the
hash of each generated file.  ``versions`` verifies those hashes at replay
time, which is what makes a run reproducible from its trace directory.
"""
