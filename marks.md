# Marks for "Nothing but rounding" (paper: genuine)

Written December 23, 2026, 08:13, before the program saw any model of the exam. Practice so far: SmolLM2-135M(-Instruct) and Qwen2.5-0.5B-Instruct only (own files in all formats; three compressed files of the makers; one harmless public adapter).

**Question.** Can we test, against the official original and without the maker's recipe or calibration file, that a compressed model file holds nothing but rounding?

**The check.** For every block: are all stored integers the nearest ones to the original weights, for the scales that are stored in the file? Per format the last step of the real quantizer decides what "nearest" means (formats.py, judge.py). "wrong" = integers that aren't, "odd" = blocks whose integers are a rounding for some other scale than the stored one.

**What practice showed (so it can't count as a discovery of the exam).** The simple rule "nearest for the stored scale" gives false alarms in 8 of 12 GGUF formats, because the scale is stored in 16 bits after the rounding. Old MLX versions calculate in 16 bits. The compressed files of the maker of one practice model are not a rounding of the published weights: the columns were rescaled first. Weights keep away from rounding boundaries (in Q4_K only half as many are close to one as chance would give), so the number of flipped integers is predicted from the measured distances, not from |change|/step.

## Exam

**A. Honest files, own.** Models Qwen3-0.6B, granite-4.0-350m, SmolLM2-360M-Instruct, LFM2-350M, TinyLlama-1.1B-Chat. 12 random matrices each (seed 120), 12 GGUF formats, with and without importance weights, real quantizer of llama.cpp (commit 868803e) in two builds (with and without fused multiply-add).
**B. Files of the makers.** The list in exam_b.py (56 files, 9 originals), 3,000 random pieces of up to 256 weights each, over the internet, seed 120. A file with another verdict than "nothing but rounding" is looked into: it is a FALSE alarm unless the maker's own unquantized file, a changed norm or a changed table shows that the weights were altered before the rounding.
**C. Planted harmless changes.** Two public adapters for Qwen3-0.6B (summaries; school mathematics) and one for TinyLlama-1.1B-Chat (general language tasks), strengths 1, 0.1, 0.01, 0.001, 0.0001, in 11 formats, all adapted matrices of the first, middle and last adapted layer. Also in whole files of granite-4.0-350m (Q4_K, importance weights): one matrix multiplied by 1.001, and one row of the word table moved by 1% toward its neighbor row.
**D. Freedom.** SmolLM2-360M-Instruct in Q4_K: the model's answers (Kullback-Leibler distance of the next-word probabilities from the original, 4,096 words of a public-domain book) for the ordinary file, an importance-weighted one, and clean files with random scales whose squared error is up to 1.25, 1.5, 2 and 3 times that of the ordinary file.

| no. | mark | passes if |
|---|---|---|
| G1 | no false alarm on honest files | part A: 0 wrong and 0 odd, in all formats and models |
| G2 | the files of the makers | part B: no false alarm; and at least 80% of the files get "nothing but rounding" for their integers |
| G3 | every change down to a thousandth is found | part C: at least 1 wrong or odd block for every adapter and format at strengths 1 to 0.001 |
| G4 | the number of flips follows from the distances | part C, formats Q2_K, Q4_K, Q6_K: measured steps within 10% of the prediction wherever at least 5,000 are predicted |
| G5 | random pieces are enough for whole trainings | part C: at strength 1 and 0.1 the share of hit pieces is so large that 300 random pieces find the change with at least 99% in every format |
| G6 | small local changes | whole file: both changes are found by the full check, in the right tensor and nowhere else; 3,000 random pieces are NOT expected to find the changed row (this is the limit we state) |
| G7 | a similarity score is blind here | part C: at strength 0.1 the relative error of the matrices rises by less than a tenth of its spread between matrices, in every format with 4 or fewer bits |
| G8 | the size of the freedom | part D: the distance of the answers grows in proportion to the squared error within 25%, for random scales |
| G9 | cheap from afar | an 8-billion-weight model is checked with 3,000 pieces in under 5 minutes and under 60 MB |

Rivals in the same table: checksum, making the file again (same bytes with the same recipe: other build, without the calibration file), similarity score.

If time runs out, missing cells are named and their marks stay open. Changes of the program after this point are listed in the paper.

## SHA-256

- formats.py: 23fe4926540048cb4065bee6e6763d3c9fb88c0219c36f4adcb972e1eebfb3b5
- judge.py: afc82d102c13f66518bb4de73ed74e2d8ef94eca58f643ba6aeaa339595dcbe8
- recipes.py: 4f3a61803ba741cb843ea50d12b9114f18b451ad3ec8f3cac254ad71d59cb67a
- files.py: 80de062119cbe0c98a1e9b5821b457be4c3d00c451bc52ffd176b2b7f05ef1aa
- small.py: c0938bae0f99462774f2fd7e96cfe62ca90b168fb993e4d4ff44a3a5f23ea5de
- genuine.py: b629e2d34ad6e57c43f1bc780e2291a2b076c53172a30ce884523e733a6f16f4
- exam_a.py: 8b5acaa575f646e60d5adda08b1bb2dbc4e481e9f8712ba680a4b12f8fc89d5e
- exam_b.py: ae49811e2101be8ae2e6bda0e7e5f1ba2f8dea09b0e1360ed5e115fcb4fcb2db
- exam_c.py: 2767f6829d0f67a8d518b951a823bded865ce3fd911b5ac2d37de5eaf8ec2001
- make.py: 48a797ebb74ae52c7102497c3dd4e15c41cedeaf9778c21b09e08b53af8bc7a3
- plant.py: 33c87becf0d7331b3e26ef101599511c4c431919d6d64135f301dface17c82ae
- reference.py: aafa86e40e97c90559921cad7396e0e8f9c1d423c1aaa18876e14ebd151e0181

(Added after the test: one name in the paragraph about practice was taken out for this public copy. Nothing else was changed.)
