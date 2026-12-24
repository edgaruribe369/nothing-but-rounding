# nothing-but-rounding

> **Status, December 23, 2026: working draft, not peer reviewed.** The programs, the tests and the exam are complete; six of nine marks were met. Still open: a strict review, and the maker's side of the story for five files that aren't plain roundings of the published weights.

**Does a compressed model file hold the official model, and nothing else?** `genuine.py` compares the file with the original and tells you. It needs no recipe, no calibration file and no graphics chip, and it can check public files without downloading them whole.

The basic test isn't our invention: the open program [Assay](https://github.com/queryeye/assay) has made it since December 14, 2026. This project adds what a passed test proves, whether the steps are the ordinary ones too, and a check from afar. See [What was known before](#what-was-known-before).

Most people don't run the original of an open language model. They run a copy with 4 or 8 bits per weight, often made by somebody else. A checksum says that you got the file that was uploaded. It doesn't say what was done to the model before the upload.

A compressed file stores a *step* for every small group of weights, and one small integer per weight. The number that your computer uses is step times integer. The step is in the file and the official weights are public. So anybody can test: is every integer the nearest one to the official weight?

| step 0.5 | | | | | |
|---|---|---|---|---|---|
| official weights | 0.63 | -1.20 | 0.10 | 1.72 | |
| an honest copy stores | 1 | -2 | 0 | 3 | all nearest |
| a copy made after a little more training stores | 1 | **-3** | 0 | **4** | two are not |

If all of them are nearest, the file is, bit for bit, what rounding the official weights with these steps gives. No additional training can be in the integers then. It could only sit in the choice of the steps, and the program tells you whether those are the ordinary ones.

## Use it

```
pip install numpy
python genuine.py ORIGINAL COPY                    # folders or files on your disk: checks every integer
python genuine.py ORIGINAL COPY --blocks 3000      # random pieces; both sides may stay on Hugging Face
```

`ORIGINAL` is a folder with safetensors files or a repository (`owner/name` or `owner/name@revision`). `COPY` is a `.gguf` file, a folder in MLX or FP8 format, or a repository (`owner/name/file.gguf` or `owner/name`). For example:

```
$ python genuine.py allenai/OLMo-2-0425-1B-Instruct allenai/OLMo-2-0425-1B-Instruct-GGUF/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf --blocks 3000

  format   tensors         weights         checked  not nearest   ties scales explained   error
  Q6_K          17     373,293,056         185,344            0      0            99.0%   1.000
  F32           65         133,120         133,120            0      0           100.0%       -
  Q4_K          97   1,111,490,560         582,656            0      0            99.3%   1.000
  scales explained: blocks that are bit for bit what the ordinary recipe without calibration gives. error: distance from the original, 1 = as with that recipe

  small parts:
    settings               same (8 compared)
    special tokens         same (1 compared)
    words                  same (100,352 words)
    merges                 same (100,000)
    chat template          same (508 characters)
    not compared           6 settings (model, pre, token_type, bos_token_id, unknown_token_id, padding_token_id)

  source: as published;  read 2.6 MB of the original and 5.8 MB of the copy in 16.7 s

  NOTHING BUT ROUNDING: all 901,120 checked integers are what rounding the official weights with the stored scales gives.
  SCALES EXPLAINED: 99.20% of the blocks have exactly the scales of the ordinary recipe. Builds of llama.cpp with fused arithmetic differ in up to 3%. In the other blocks the squared error is at most 1.02 times the usual one.
  3,000 random pieces of the large matrices were read, and all were clean. So with 95% certainty at most 0.10% of all pieces differ. A few changed weights can't be excluded this way; the small parts were read completely.
  This is no statement about quality: coarse rounding can still make a bad file. And it says nothing about the original itself.
```

| answer | meaning | exit code |
|---|---|---|
| NOTHING BUT ROUNDING, SCALES EXPLAINED | every checked integer is the nearest one, and the steps are the ones of the public recipe | 0 |
| NOTHING BUT ROUNDING, SCALES CHOSEN BY THE MAKER | every checked integer is the nearest one; the steps come from somewhere else. That is normal for files made with an importance matrix. If the maker publishes this matrix, add `--imatrix FILE` | 3 |
| SOMETHING ELSE | some integers are not nearest, and the program names the matrices. This isn't proof of anything bad: see below | 1 |
| WRONG PLACES, UNUSUAL SCALES | the integers come from rounding official weights, but matrices have changed places, or the stored steps are not the ones that were used | 1 |
| INCOMPLETE, ONLY A WEAKER STATEMENT | matrices are missing or have no partner in the original, or the format has no nearest rule (GPTQ) | 2 |

The word list, special tokens, settings and chat template are compared too, and always completely. A file can be clean in its weights and changed there; then the program says SMALL PARTS DIFFER, and the exit code is 1.

**If the answer is SOMETHING ELSE,** the usual reasons are harmless. The original may have been updated after the copy was made: `--versions` tries the older versions of a repository. Some makers rescale columns before rounding (AWQ); the program looks for that and says so. Or the maker used a converter whose rule this program doesn't know yet.

More options: `--full embd` reads tensors with this name completely, `--all` shows every tensor, `--json FILE` saves everything, `--seed` chooses the random pieces.

## What the check cannot see

- **The room in the steps.** Somebody who chooses the steps on purpose can move a clean file a little. We tried all steps on real weights: with a tenth more squared error, a clean file can move along a direction chosen in advance by 0.15 to 0.27 times the length of the rounding error. A small training can be smaller than that. So SCALES CHOSEN BY THE MAKER is no proof against somebody who prepares the steps. SCALES EXPLAINED is: then nothing is left to choose, except in the few blocks (up to 3%) where different builds of the quantizer differ, and, with `--imatrix`, the matrix itself: one number per column, for all rows together.
- **A few changed weights, if you read random pieces.** With 3,000 clean pieces, at most 0.1% of all pieces differ (95% confidence). One changed row in the word table slips through. For a file that matters, check everything.
- **Quality.** Coarse rounding can ruin a model, and a clean file can be a bad file.
- **The original.** If the official model is bad, a clean copy is bad in the same way.
- **Programs around the file.** What a server really runs isn't visible in a file.

This is a research tool. A clean result is a statement about numbers, not a security certificate.

## Results

We wrote down nine marks before the test ([marks.md](marks.md)). Six were met, three were missed. The paper, [Nothing but Rounding](paper/nothing-but-rounding.pdf), says why and holds the proofs.

| test | result |
|---|---|
| Our own honest files: 5 models, 12 formats, two builds of the real quantizer | 4,156,858,368 integers, 0 false alarms |
| Compressed files that the makers of nine models published | 49 of 55 hold nothing but rounding in their weights. The first run had 5 false alarms, since repaired, so this mark was missed |
| Three small harmless trainings, merged before rounding, 11 formats | found in 33 of 33 cases; at a tenth of the strength in 30, at a thousandth in 17 (mark missed) |
| The same with only 300 random pieces | 28 of 33, at a tenth 20 (mark missed) |
| Number of integers that a change moves | predicted within 7% |
| Making the file again with the other build and comparing bytes | same bytes in 0 of 60 matrices in Q4_K |
| A model with 8 billion weights from afar | 33 MB, 73 seconds |

The other six files of the makers are not roundings of the weights that are published today. One belongs to an older version of its original, four show signs of columns that were rescaled first (some guides suggest this for a better copy), and one we couldn't explain at first. We have found the cause of that one and of two others since then; it will stand here after the maker has had time to look at it. We see no hint of harm in any of them. Five of the six are by one maker. The result files leave these five out for now; `results/five_files_without_names.json` holds their numbers. 17 of the 55 files also carry another chat template than the original has today.

## Formats

| format | what is tested |
|---|---|
| Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (all variants, with and without importance matrix) | nearest integer for exactly the stored steps, no tolerance. Honest files can't cause a false alarm (theorem 2 of the paper) |
| Q8_0, Q4_0, Q5_0, Q4_1, Q5_1 | the one honest result; with an importance matrix the steps that the quantizer tries |
| IQ4_XS, IQ4_NL | nearest value for a step that is stored rounded |
| MLX with 2 to 8 bits | one honest result, for old and new versions |
| FP8 with scales | nearest FP8 number, two converters |
| f16, bf16, f32 | the same number, or its rounding |
| GPTQ | only a weaker statement: how far away, and how much larger the error is than the smallest possible |
| IQ1, IQ2, IQ3, AWQ containers | not supported |

## What was known before

- **[Assay](https://github.com/queryeye/assay)** (command `quant static`) tests whether every stored integer is the nearest one for the stored step. It also makes the simple formats again and compares the bytes, looks for low-rank changes in the error, checks files and templates, and can run both models side by side. By its documentation (version 0.2.5) it doesn't make the K formats again and doesn't compare MLX files. Use it, too: it looks for kinds of change that this program doesn't look for.
- **[ggufpacker](https://github.com/theadamdanielsson/ggufpacker)** makes new files in a way that everybody can repeat byte for byte. That proves more, for files that were made this way.
- **[What You Sign Is Not What You Run](https://arxiv.org/abs/2610.19498)** shows why most published files can't be made again.

New here, as far as we found: the proofs (what a clean file is; no false alarms in the K formats, with any importance matrix; how far somebody could get by choosing the steps), the bit-for-bit comparison of the steps in the K formats with the ordinary ones, random pieces over the internet with a stated chance of a miss, and the test on 55 files of the makers.

## Repeat the tests

```
python tests/test_genuine.py        # a few seconds, no download, no model
sh exam/ref/build.sh                # compiles the quantizer of llama.cpp for the larger tests
cd exam && PYTHONPATH=.. python exam_a.py FOLDER NAME
```

`exam/` holds the programs of the test (except the one that searched for the room in the steps; its results are in `results/f.json`), `results/` what they found (`makers_first_run` with the program of the marks, `makers_final` after the repairs). The three trainings are public adapters; the result files don't name their authors, because nothing is wrong with them. The program changed twice after the marks: `results/hashes_repaired_program.txt` belongs to the run in `makers_final`, `results/hashes_published_program.txt` to the program in this folder. It checked nine of the files again (`results/h.json`) and came to the same verdicts.

## License

Programs: Apache License 2.0. Texts, figures and result files: CC BY 4.0. See [NOTICE](NOTICE).
