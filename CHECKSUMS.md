# Checksums of the dataset archives

Download links: [`DATASETS.md`](DATASETS.md). Verify all the archives you downloaded, from the folder that holds them:

```bash
sha256sum -c --ignore-missing /path/to/FloCoRE/datasets.sha256
```

Each archive also holds a `SHA256SUMS` of its contents: run `sha256sum -c SHA256SUMS` in the extracted folder.

| Archive | Bytes | MD5 | SHA-256 |
|---|--:|---|---|
| `IMDB.tar.gz` | 146572777 | `d58b7f518999c775d166d0ad36337ec9` | `1443ab4cdade9775f9e71108af43fe7464220181824a7c338e0e544b280637a5` |
| `TPCH-skew.tar.gz` | 291341790 | `92f463111b66301f4b1946d1d11348e6` | `4b03c7a342b5decff3d7af258a543c61e1603a6ef1cbb66bc8effde0379bde60` |
| `TPCH-unif.tar.gz` | 407913722 | `31d785179b9ed4d6c2a38b4c6ca4c2b1` | `7c5f8043ee7b1e6bf97b42c3b14f6a19dbd44f7c001936f1d9e1fac29af82f5f` |
| `TPCDS.tar.gz` | 332343214 | `45286d9e45c0dff228ce908985f6a3ef` | `2f8ea7c04aaebf82c73987d0d8df53596e97b7889dd2d57fe03de66542c22e2e` |
| `STATS.tar.gz` | 71640579 | `b5d2e5cbfb450a05b52e27fe65507dfe` | `e73768013ecf419a461fc0bb4a24e0c1da312f2b6f1edf04b34da602a5ad618c` |
| `IMDB-drift.tar.gz` | 786927432 | `9087bacc5937a0ce7653fe2548716ab4` | `74cfb7042567abadccf8044e80ddac01698b759bf829680db68361f32df3e0e6` |
