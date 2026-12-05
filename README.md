# pitch-vectors（pitching-atlas に統合済み）

**このリポジトリは更新しない。** 内容はすべて
[pitching-atlas](https://github.com/seal-husband/pitching-atlas) に統合した。

- 記事の本筋（Pitch Plane と、持ち球の配分による投手の地図）は pitching-atlas の `src/`
- ここでの探索の過程（球面への投影、多変量スペクトル分解、二つの扇など）は pitching-atlas の `explore/`
  （番号はここと同じ。ここの番号と pitching-atlas のファイルの対応は `explore/README.md` にある）

コードはここにも残してあり、`python run_all.py` で動くが、修正は pitching-atlas にだけ入れる。

## データとライセンス

Statcast のデータの権利は MLB Advanced Media にあり、個人的・非商用の利用に限られる。
このリポジトリには、一球単位のデータも、そこから作った中間結果・表・ページ用データも含めない。

コードは MIT ライセンス（`LICENSE`）。データには適用されない。
