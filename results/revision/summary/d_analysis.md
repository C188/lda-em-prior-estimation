# D regression analysis (R11)

- Loaded 147600 pool rows from 360 d_run CSV files.

- Seeds: 35..64, tasks: 6, K: [5, 10]


## Main regret comparisons

| scope | metric | method | comparison | mean | delta | lo | hi | wins | section |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRIMARY | regret_nll | P0 | vs_A3 | 0.1576 | 0.0806 | 0.0767 | 0.0843 | 4.0000 | main |
| PRIMARY | regret_nll | A3 | vs_A3 | 0.0770 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | main |
| PRIMARY | regret_nll | P5 | vs_A3 | 0.3083 | 0.2314 | 0.1876 | 0.2777 | 0.0000 | main |
| PRIMARY | regret_nll | P5map_a1 | vs_A3 | 0.1131 | 0.0362 | 0.0265 | 0.0467 | 3.0000 | main |
| PRIMARY | regret_nll | P5map_a5 | vs_A3 | 0.0870 | 0.0101 | 0.0045 | 0.0160 | 9.0000 | main |
| PRIMARY | regret_nll | P5map_a20 | vs_A3 | 0.0773 | 0.0004 | -0.0030 | 0.0037 | 13.0000 | main |
| PRIMARY | regret_nll | P5map_a50 | vs_A3 | 0.0831 | 0.0061 | 0.0035 | 0.0087 | 7.0000 | main |
| PRIMARY | regret_nll | Shrink_0.90 | vs_A3 | 0.1009 | 0.0239 | 0.0157 | 0.0326 | 8.0000 | main |
| PRIMARY | regret_nll | Shrink_0.95 | vs_A3 | 0.1185 | 0.0415 | 0.0311 | 0.0528 | 4.0000 | main |
| PRIMARY | regret_nll | P5map_a5 | vs_P5 | 0.0870 | -0.2213 | -0.2638 | -0.1810 | 24.0000 | main |
| PRIMARY | regret_acc | P0 | vs_A3 | -5.9575 | -2.5871 | -2.8599 | -2.3234 | 6.0000 | main |
| PRIMARY | regret_acc | A3 | vs_A3 | -3.3704 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | main |
| PRIMARY | regret_acc | P5 | vs_A3 | -3.7371 | -0.3667 | -0.6507 | -0.0605 | 12.0000 | main |
| PRIMARY | regret_acc | P5map_a1 | vs_A3 | -3.6443 | -0.2739 | -0.5523 | 0.0208 | 13.0000 | main |
| PRIMARY | regret_acc | P5map_a5 | vs_A3 | -3.4654 | -0.0951 | -0.3706 | 0.1986 | 15.0000 | main |
| PRIMARY | regret_acc | P5map_a20 | vs_A3 | -3.3328 | 0.0375 | -0.2132 | 0.2846 | 16.0000 | main |
| PRIMARY | regret_acc | P5map_a50 | vs_A3 | -3.4699 | -0.0995 | -0.3383 | 0.1291 | 13.0000 | main |
| PRIMARY | regret_acc | Shrink_0.90 | vs_A3 | -3.3452 | 0.0252 | -0.2582 | 0.3260 | 17.0000 | main |
| PRIMARY | regret_acc | Shrink_0.95 | vs_A3 | -3.5290 | -0.1586 | -0.4401 | 0.1392 | 13.0000 | main |
| PRIMARY | regret_acc | P5map_a5 | vs_P5 | -3.4654 | 0.2717 | 0.2100 | 0.3400 | 23.0000 | main |
| PRIMARY | bacc_diff | P0 | vs_A3 | 8.1011 | 5.7770 | 5.4088 | 6.1321 | 24.0000 | main |
| PRIMARY | bacc_diff | A3 | vs_A3 | 2.3241 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | main |
| PRIMARY | bacc_diff | P5 | vs_A3 | -2.0045 | -4.3286 | -4.6090 | -4.0421 | 0.0000 | main |
| PRIMARY | bacc_diff | P5map_a1 | vs_A3 | -1.5009 | -3.8250 | -4.0909 | -3.5484 | 0.0000 | main |
| PRIMARY | bacc_diff | P5map_a5 | vs_A3 | -0.2374 | -2.5615 | -2.8202 | -2.3013 | 2.0000 | main |
| PRIMARY | bacc_diff | P5map_a20 | vs_A3 | 1.9571 | -0.3670 | -0.6001 | -0.1449 | 12.0000 | main |
| PRIMARY | bacc_diff | P5map_a50 | vs_A3 | 3.7779 | 1.4538 | 1.1946 | 1.7150 | 17.0000 | main |
| PRIMARY | bacc_diff | Shrink_0.90 | vs_A3 | -0.1207 | -2.4448 | -2.7217 | -2.1690 | 4.0000 | main |
| PRIMARY | bacc_diff | Shrink_0.95 | vs_A3 | -1.0263 | -3.3504 | -3.6279 | -3.0653 | 1.0000 | main |
| PRIMARY | bacc_diff | P5map_a5 | vs_P5 | -0.2374 | 1.7671 | 1.6236 | 1.9145 | 24.0000 | main |
| STRONG | regret_nll | P0 | vs_A3 | 0.4224 | 0.2280 | 0.2195 | 0.2358 | 0.0000 | main |
| STRONG | regret_nll | A3 | vs_A3 | 0.1944 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | main |
| STRONG | regret_nll | P5 | vs_A3 | 0.3090 | 0.1146 | 0.0794 | 0.1510 | 5.0000 | main |
| STRONG | regret_nll | P5map_a1 | vs_A3 | 0.1611 | -0.0334 | -0.0423 | -0.0241 | 9.0000 | main |
| STRONG | regret_nll | P5map_a5 | vs_A3 | 0.1558 | -0.0386 | -0.0447 | -0.0323 | 10.0000 | main |
| STRONG | regret_nll | P5map_a20 | vs_A3 | 0.1828 | -0.0116 | -0.0159 | -0.0074 | 7.0000 | main |
| STRONG | regret_nll | P5map_a50 | vs_A3 | 0.2273 | 0.0328 | 0.0293 | 0.0362 | 2.0000 | main |
| STRONG | regret_nll | Shrink_0.90 | vs_A3 | 0.1615 | -0.0330 | -0.0413 | -0.0243 | 9.0000 | main |
| STRONG | regret_nll | Shrink_0.95 | vs_A3 | 0.1667 | -0.0278 | -0.0378 | -0.0173 | 9.0000 | main |
| STRONG | regret_nll | P5map_a5 | vs_P5 | 0.1558 | -0.1532 | -0.1858 | -0.1209 | 12.0000 | main |
| STRONG | regret_acc | P0 | vs_A3 | -15.2607 | -8.0786 | -8.5353 | -7.5848 | 0.0000 | main |
| STRONG | regret_acc | A3 | vs_A3 | -7.1821 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | main |
| STRONG | regret_acc | P5 | vs_A3 | -5.1618 | 2.0203 | 1.7181 | 2.3286 | 8.0000 | main |
| STRONG | regret_acc | P5map_a1 | vs_A3 | -5.2003 | 1.9819 | 1.6881 | 2.2862 | 9.0000 | main |
| STRONG | regret_acc | P5map_a5 | vs_A3 | -5.3861 | 1.7961 | 1.5197 | 2.0750 | 10.0000 | main |
| STRONG | regret_acc | P5map_a20 | vs_A3 | -6.1651 | 1.0171 | 0.7755 | 1.2525 | 10.0000 | main |
| STRONG | regret_acc | P5map_a50 | vs_A3 | -7.4686 | -0.2865 | -0.5121 | -0.0414 | 4.0000 | main |
| STRONG | regret_acc | Shrink_0.90 | vs_A3 | -5.1896 | 1.9925 | 1.6948 | 2.2970 | 10.0000 | main |
| STRONG | regret_acc | Shrink_0.95 | vs_A3 | -5.1509 | 2.0312 | 1.7325 | 2.3383 | 9.0000 | main |
| STRONG | regret_acc | P5map_a5 | vs_P5 | -5.3861 | -0.2242 | -0.2976 | -0.1521 | 5.0000 | main |
| STRONG | bacc_diff | P0 | vs_A3 | 12.7413 | 8.7563 | 8.1178 | 9.4203 | 12.0000 | main |
| STRONG | bacc_diff | A3 | vs_A3 | 3.9850 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | main |
| STRONG | bacc_diff | P5 | vs_A3 | -0.1035 | -4.0886 | -4.4410 | -3.7668 | 0.0000 | main |
| STRONG | bacc_diff | P5map_a1 | vs_A3 | 0.7476 | -3.2374 | -3.5565 | -2.9455 | 0.0000 | main |
| STRONG | bacc_diff | P5map_a5 | vs_A3 | 2.9148 | -1.0702 | -1.3277 | -0.8266 | 3.0000 | main |
| STRONG | bacc_diff | P5map_a20 | vs_A3 | 6.4146 | 2.4295 | 2.2191 | 2.6703 | 8.0000 | main |
| STRONG | bacc_diff | P5map_a50 | vs_A3 | 8.9712 | 4.9862 | 4.6780 | 5.3087 | 12.0000 | main |
| STRONG | bacc_diff | Shrink_0.90 | vs_A3 | 2.8516 | -1.1334 | -1.4152 | -0.8522 | 2.0000 | main |
| STRONG | bacc_diff | Shrink_0.95 | vs_A3 | 1.5478 | -2.4372 | -2.7604 | -2.1388 | 1.0000 | main |
| STRONG | bacc_diff | P5map_a5 | vs_P5 | 2.9148 | 3.0183 | 2.8502 | 3.1868 | 12.0000 | main |

## Per-K regret_nll on PRIMARY

| K | metric | A3_mean | P5_mean | P5map_a5_mean | P5map_a5_minus_A3 | lo | hi | section |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5.0000 | regret_nll | 0.0910 | 0.4445 | 0.1092 | 0.0181 | 0.0100 | 0.0268 | by_K |
| 10.0000 | regret_nll | 0.0629 | 0.1722 | 0.0649 | 0.0020 | -0.0035 | 0.0074 | by_K |