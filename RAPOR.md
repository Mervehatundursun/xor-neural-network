# XOR Problemi Deneyi - Kisa Rapor

## 1. Amac
XOR probleminin tek katmanli perceptron ile cozulemedigini, gizli katman eklenen cok katmanli bir yapay sinir agi ile cozulebildigini gostermek.

## 2. Kullanilan Yontem
- Veri: XOR dogruluk tablosu
  - Girdiler: [0,0], [0,1], [1,0], [1,1]
  - Ciktilar: [0,1,1,0]
- Model 1: Tek katmanli perceptron (lojistik regresyon)
- Model 2: Iki katmanli sinir agi (2 -> 4 -> 1), sigmoid aktivasyonu, geri yayilim (backpropagation)

## 3. Deney Sonucu
- Tek katmanli model XOR probleminde tam basari saglayamadi.
- Iki katmanli model XOR desenini ogrendi ve dogru siniflandirma yapti.

## 4. Yorum
XOR problemi dogrusal olarak ayrilabilir olmadigi icin tek katmanli yapi yetersizdir. Gizli katman, dogrusal olmayan donusum sagladigindan modelin daha karmasik desenleri ogrenmesini mumkun kilmistir.

## 5. Calistirma
```bash
python xor_model.py
```
