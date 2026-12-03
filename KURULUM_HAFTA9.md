# 9. hafta

Bu hafta "rakam değil" uyarısı yeniden yapıldı, açıklama düğmesi tahminin altına taşındı ve uygulamanın son sürümü bütün testlerden geçirildi.

## Rakam dedektörü

```
python 14_rakam_degil_dedektor.py rakam_verisi.zip
python 7_uygulama_olustur.py
```

Rakam modelinin yanına "rakam mı, değil mi" diye karar veren ikinci bir model eğitilir (5 tohum, CPU'da yaklaşık 15 dakika; ilk çalıştırmada veri hazırlığı da eklenir). Rakam olmayan veri (EMNIST harfleri ve Quick, Draw! çizimleri) ilk çalıştırmada GitHub'daki kopyalardan indirilir, dosyaların SHA-256 özetleri denetlenir ve `veri/rakam_degil_h9.npz` dosyasına kaydedilir. `rakam_verisi.zip`, Drive'dan indirilen kullanıcı testi klasörüdür. Verilmezse kullanıcı testindeki ölçümler atlanır.

Uygulamaya 42 numaralı tohumun dedektörü alınır (`onnx/dedektor_int8.onnx`), eşikler `onnx/bilgi.json` dosyasına yazılır. Sonuçlar `cikti/hafta9_rakam_degil.json`, `cikti/hafta9_rakam_degil_tohumlar.csv` ve `cikti/hafta9_rakam_degil_ayrinti.csv` dosyalarında.

## Test

```
python testler/hafta9_testi.py rakam_verisi.zip
```

"Rakam değil" kararının uygulamada ve Python'da aynı çıktığını (onnxruntime-web ve yedek hesaplayıcıyla), "Neden?" düğmesinin telefon ve bilgisayar boyutundaki yerini ve tahmin süresini denetler. Sonuç `cikti/hafta9_testi.json`, ekran görüntüleri `cikti/hafta9_ekran/`.

Son sürüm önceki haftaların testlerinden de yeniden geçirildi (`hafta6_testi.py`, `hafta7_testi.py`, `hafta8_testi.py`, `hafta8_duzeltme_testi.py`, `hafta8_firefox_testi.py`, `uygulama_testi.py`, `on_isleme_testi.py`). Bu çalıştırmanın çıktıları `cikti/hafta9_son_surum/` klasöründe. Önceki haftaların kendi çıktıları değiştirilmedi.
