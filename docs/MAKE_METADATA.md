# Making metadata.csv for a folder of clips

If you already have one clip per sentence, `./make-metadata.sh FOLDER` writes `metadata.csv` for you (after
`./install.sh`). Whisper writes down each clip on the CPU (53 clips, 4.6 minutes of speech, took about 30 seconds in
the test container). Unreadable clips, ones under 0.8 s and ones with no speech are left out, and
`metadata-review.txt` lists them plus the clips to listen to (words Whisper was unsure of, over 15 s, distorted or
very quiet). Correct those lines in `metadata.csv`, then run it again with `--zip voice.zip` (and no `--force`):
that packs your corrected file and the clips without running Whisper again. It never replaces an existing
`metadata.csv` or `.zip` unless you add `--force`, and never a clip or the script it reads.

- `--script script.csv` (a metadata.csv you read from, such as the page's sample): name each clip after its line
  (`clip_0001.wav` for `clip_0001|…`). A clip that says its line (allowing for a few words Whisper mishears) gets
  the script's text; one that says something else is left out and listed, so a misread or misnumbered clip is
  caught. A clip with no line in the script keeps the text Whisper heard. If no clip name matches a line, it stops
  and says so. If the sample sits in the clip folder as `metadata.csv`, rename it (e.g. `script.csv`) first.
- `--zip voice.zip`: also writes a `.zip` the page imports, with mp3/m4a/flac clips converted and names with spaces
  or brackets made usable (`Take 1 (final).wav` becomes `wav/Take_1_final.wav`). Without it, the csv matches the
  files only when every clip is a `.wav` with a plain name; the tool says so when one is not.
