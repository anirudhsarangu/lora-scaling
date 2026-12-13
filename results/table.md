| Run | Train examples | Test accuracy (± 1 SE) | Format rate |
|---|---|---|---|
| Zero-shot (raw Q/A prompt) | 0 | 0.126 ± 0.009 | 0.005 |
| Zero-shot (chat prompt) | 0 | 0.944 ± 0.006 | 0.987 |
| LoRA r=4, 1.5k | 1,500 | 0.846 ± 0.010 | 0.975 |
| LoRA r=32, 1.5k | 1,500 | 0.854 ± 0.010 | 0.976 |
| LoRA r=4, 7.5k | 7,473 | 0.858 ± 0.010 | 0.976 |
| LoRA r=32, 7.5k | 7,473 | 0.853 ± 0.010 | 0.980 |
| LoRA r=128, 7.5k | 7,473 | 0.863 ± 0.009 | 0.976 |
