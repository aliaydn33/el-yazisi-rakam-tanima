"""
HAFTA 9 - "Rakam degil" uyarisinin duzeltilmesi (H5, IG-07)

IG-07 gereksinim analizinde "olmazsa olmaz"dir: rakam olmayan cizimlerin en az %80'i reddedilmeli, gercek rakamlarin
en fazla %5'i reddedilmelidir (H5). 6. haftada uygulama modeli rakama benzemeyen EMNIST harflerinin %62,2'sini,
gorulmemis Quick, Draw! kategorilerinin %58,6'sini reddetti. Kullanici testinde gercek rakam olmayan cizimlerin %42,1'i
reddedildi, gercek rakamlarin %11,8'i yanlislikla reddedildi.

Yontem (sonuclara bakmadan once belirlendi):
  Rakam modeli degistirilmez, dogrulugu ayni kalir. Yanina cizimin rakam olup olmadigina karar veren ikinci bir model
  (rakam dedektoru) eklenir. 6. haftadaki aykiri ornekle egitimden farki, rakam modelinin rakam olmayan cizimlerle
  egitilmemesidir; 6. haftada bu yontemin uygulamaya alinmamasinin nedeni rakam dogrulugundaki dususti.
  Dedektor LeNet-5 benzeri yapidadir, yalnizca son katmani 2 cikislidir (rakam / rakam degil). Egitim verisi
  uygulamadaki on islemeyle hazirlanmis 28x28 goruntulerdir.

  Ilk deneme ve duzeltmesi: Ilk denemede rakamlar yalnizca QMNIST'ten (taranmis kagit), rakam olmayanlar EMNIST
  harfleri ve Quick, Draw! cizimlerinden (vuruslardan cizilmis) alindi. Bu dedektor dogrulama kumesindeki dokunmatik
  rakamlarin %89'unu "rakam degil" saydi: rakamin seklini degil, goruntunun nasil olustugunu (taranmis mi, ekranda mi
  cizilmis) ogrenmisti. Bu yuzden egitim verisi, her iki sinifta da iki cizim bicimi bulunacak sekilde degistirildi:
    rakamlar        : QMNIST egitim kumesi (%10'u dogrulama icin ayrilir), ayni rakamlarin iskeletine indirilip
                      uygulamadaki gibi esit kalinlikta cizgiyle yeniden cizilmis halleri (cizgi_stili) ve dokunmatik
                      dogrulama kisilerinin yarisinin (26 kisi) cizimleri. Dokunmatik verinin test kisileri (202) hic
                      kullanilmaz.
    rakam olmayanlar: EMNIST harflerinin egitim kismi (6. haftadaki 30.000 harf; rakama benzeyen O, I, L, Z, S, B, G, Q
                      haric), ayni harflerin yeniden cizilmis halleri ve 16 Quick, Draw! kategorisi ("pencil" tek bir
                      cizgi olarak cizildiginde 1 rakamindan ayirt edilemedigi icin cikarildi); %20'si dogrulama
  Esikler dokunmatik dogrulama kisilerinin diger yarisinda (25 kisi) secilir.
  Veri kaynaklari: 6. haftadaki Quick, Draw! dosyalari (storage.googleapis.com) ekibin calisma ortamindan
  indirilemedigi icin rakam olmayan veri GitHub'daki kopyalardan hazirlanir (rakam_olmayanlar_h9):
    EMNIST harfleri: NIST'in yayimladigi dosyalarin aynisi (github.com/ivarreukers/emnist-letters). 6. haftadaki 300
                     ornekle karsilastirildi: goruntuler ayni, 300 ornegin 293'u piksel piksel ayni, kalan 7'sinde on
                     islemedeki kucuk sayisal farklar var (en fazla 9/255).
    Quick, Draw!   : Google Quick, Draw! sadelestirilmis vuruslari (CC BY 4.0), 20 kategorinin kopyasi
                     (github.com/Forevernight616/QuickDrawnSimplified). 16 kategori egitimde, lightning, moon ve face
                     yalnizca testte kullanilir. Ayrica 6. haftanin gorulmemis 8 kategorisinden 300 cizim
                     (cikti/hafta6_ornek_rakam_degil.npz) testte kullanilir.
  Kullanici testinde katilimcilardan istenen sekillerden yildiz, kalp ve gulen yuz egitimde yoktur; harfler egitimde
  EMNIST'ten (baska kisilerin el yazisi) vardir.
  Karar: dedektorun "rakam degil" olasiligi esigin ustundeyse ya da rakam modelinin en olasi rakama verdigi olasilik
  (MSP) esigin altindaysa cizim reddedilir.
  Esikler: 6. haftada dokunmatik dogrulamada %5 yanlis ret veren esik toplanan veride %10,5, kullanici testinde %11,8
  vermistir (yaklasik 2,2 kat). Bu kayma hesaba katilarak esikler dokunmatik dogrulama kisilerinde (esik icin ayrilan
  25 kisi) toplam %2 yanlis ret verecek sekilde secilir: MSP esigi tek basina %1, dedektor esigi ikisi birlikte %2.
  5 tohum egitilir, uygulamaya 6. haftadaki gibi tohum 42 alinir. Esikler uygulamanin calistirdigi 8 bitlik
  modellerin ciktilarindan secilir.

Olcum (ayarda hic kullanilmayan veriler):
  EMNIST harflerinin test kismi (rakama benzeyenler ayri), gorulmemis 8 Quick, Draw! kategorisi, dokunmatik test
  kisileri, MNIST test, toplanan veri (20 kisi) ve kullanici testindeki gercek cizimler (19 kisi, Drive'daki kayitlar).
  Kullanici testi icin %95 guven araligi kisi bazinda yeniden ornekleme ile hesaplanir.

Calistirma:  python 14_rakam_degil_dedektor.py rakam_verisi.zip      (Drive'dan indirilen kullanici testi kayitlari)
             python 14_rakam_degil_dedektor.py --deneme              (internetsiz deneme: sentetik veri, 2 tohum)
Sonra:       python 7_uygulama_olustur.py
Rakam olmayan veri ilk calistirmada GitHub'dan indirilip veri/rakam_degil_h9.npz'ye kaydedilir.
"""
import argparse
import gzip
import hashlib
import importlib
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ortak import CIKTI, MODELLER, VERI, npz_yukle, mnist_formatina_getir, vuruslari_ciz
from model_yapisi import LeNet5Benzeri, baslangic, dogrulama_ayir, kayan_nokta

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
TOHUMLAR = [42, 43, 44, 45, 46]
UYGULAMA_TOHUMU = 42
MSP_RET, TOPLAM_RET = 0.01, 0.02
ONNX = "onnx"
ESIK6 = 0.9616                      # 6. haftada secilen esik (yalnizca MSP)
DEDEKTOR = "dedektor_int8.onnx"
rd6 = importlib.import_module("9_rakam_degil")
onnx6 = importlib.import_module("6_onnx_donusum")


EMNIST_ADRES = "https://raw.githubusercontent.com/ivarreukers/emnist-letters/39a3b1cf48dffd1ddb9ae96f17829ce9d2f9df83/"
QD_ADRES = "https://raw.githubusercontent.com/Forevernight616/QuickDrawnSimplified/516ead22dce9b236c32fe38a15daf78332108f26/data/processed/"
SHA256 = {"emnist-letters-train-images-idx3-ubyte.gz": "a96d4961175ca900965b160bdd03636bf21ad7bb68efc875fa0b82adf847255e",
          "emnist-letters-train-labels-idx1-ubyte.gz": "93bf4478de9adf5495fa83338ee2d66a998dc67bbecf6bfaf6ca6e24f202c0d1",
          "emnist-letters-test-images-idx3-ubyte.gz": "1ffbd6dfeea087e70a70aab345533d8555802389add6ad2f82cf7475aecc37df",
          "emnist-letters-test-labels-idx1-ubyte.gz": "929a3c9d33c507a13856e902c156052e0104f8aba428f857bf7da934c00c912e",
          "train.ndjson": "3289837c87b1fa63b3b79d9ccf16e65f5bd3eddb53282cfdc7642a0564fc0065",
          "test.ndjson": "91b23008dc6959a5c7bd4626977f85a2539a3adedb20391d666d781fa3a36f65"}
QD_TEST_H9 = ["lightning", "moon", "face"]           # egitimde kullanilmayan kategoriler
QD_CIKARILAN = ["pencil"]                            # tek cizgi olarak cizildiginde 1 rakamindan ayirt edilemiyor
QD_ADET_EGITIM, QD_ADET_TEST = 1800, 500


class RakamDedektoru(LeNet5Benzeri):
    """LeNet-5 benzeri yapi, son katman 2 cikisli: 0 = rakam, 1 = rakam degil."""
    def __init__(self):
        super().__init__()
        self.siniflandirici[-1] = nn.Linear(84, 2)


# ----------------------------------------------------------------------------------------------- veriler
def indir(ad, adres):
    """dosyayi veri/ham/hafta9 klasorune indirir (varsa indirmez) ve SHA-256 ozetini denetler"""
    klasor = os.path.join(VERI, "ham", "hafta9"); os.makedirs(klasor, exist_ok=True)
    yol = os.path.join(klasor, ad)
    if not os.path.exists(yol):
        print("   indiriliyor:", ad)
        urllib.request.urlretrieve(adres + ad, yol + ".tmp"); os.replace(yol + ".tmp", yol)
    if hashlib.sha256(open(yol, "rb").read()).hexdigest() != SHA256[ad]:
        raise SystemExit(f"{ad} beklenen dosya degil (SHA-256 tutmuyor)")
    return yol


def rakam_olmayanlar_h9():
    """EMNIST harfleri (6. haftadakiyle ayni secim ve on isleme) ve Quick, Draw! cizimleri, uygulamadaki 28x28 bicimde."""
    yol = os.path.join(VERI, "rakam_degil_h9.npz")
    if os.path.exists(yol):
        return dict(np.load(yol))
    v = {}
    for parca, kume in (("egitim", "train"), ("test", "test")):
        x = np.frombuffer(gzip.open(indir(f"emnist-letters-{kume}-images-idx3-ubyte.gz", EMNIST_ADRES)).read(), np.uint8,
                          offset=16).reshape(-1, 28, 28).transpose(0, 2, 1)
        y = np.frombuffer(gzip.open(indir(f"emnist-letters-{kume}-labels-idx1-ubyte.gz", EMNIST_ADRES)).read(), np.uint8, offset=8)
        harf = np.array([chr(ord("A") + int(t) - 1) for t in y])
        if parca == "egitim":                          # 6. haftadaki gibi 30.000 harf
            sec = np.random.default_rng(0).choice(len(x), 30000, replace=False); x, harf = x[sec], harf[sec]
        v[f"emnist_{parca}_x"] = np.stack([mnist_formatina_getir(g) for g in x]); v[f"emnist_{parca}_harf"] = harf
        print(f"   EMNIST {parca}: {len(x)} harf")
    for parca, kume, adet in (("egitim", "train", QD_ADET_EGITIM), ("test", "test", QD_ADET_TEST)):
        xs, ads, say = [], [], {}
        for satir in open(indir(f"{kume}.ndjson", QD_ADRES), encoding="utf-8"):
            o = json.loads(satir); k = o["word"]
            if (k in QD_TEST_H9) != (parca == "test") or not o.get("recognized") or say.get(k, 0) >= adet:
                continue
            vr = [list(zip(s[0], s[1])) for s in o["drawing"] if len(s[0])]
            if vr:
                xs.append(mnist_formatina_getir(vuruslari_ciz(vr))); ads.append(k); say[k] = say.get(k, 0) + 1
        v[f"qd_{parca}_x"] = np.stack(xs); v[f"qd_{parca}_ad"] = np.array(ads)
        print(f"   Quick, Draw! {parca}: {len(xs)} cizim, {len(say)} kategori")
    np.savez_compressed(yol, **v)
    return v


def incelt(b):
    """Zhang-Suen inceltme (iskelete indirme), (N, H, W) 0/1 dizilerinde toplu."""
    b = b.astype(np.uint8).copy()
    while True:
        degisti = False
        for adim in (0, 1):
            P = np.pad(b, ((0, 0), (1, 1), (1, 1)))
            p2, p3, p4, p5 = P[:, :-2, 1:-1], P[:, :-2, 2:], P[:, 1:-1, 2:], P[:, 2:, 2:]
            p6, p7, p8, p9 = P[:, 2:, 1:-1], P[:, 2:, :-2], P[:, 1:-1, :-2], P[:, :-2, :-2]
            s = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            komsu = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            gecis = sum(((s[i] == 0) & (s[i + 1] == 1)).astype(np.uint8) for i in range(8))
            k = ((p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)) if adim == 0 else ((p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            m = (b == 1) & (komsu >= 2) & (komsu <= 6) & (gecis == 1) & k
            if m.any():
                b[m] = 0; degisti = True
        if not degisti:
            return b


def cizgi_stili(x28, tohum, boyut=112, parca=1000):
    """28x28 goruntuyu iskeletine indirip uygulamadaki gibi esit kalinlikta cizgiyle yeniden cizer (taranmis
    goruntulerin ekranda cizilmis gibi gorunmesi icin)."""
    import cv2
    rng = np.random.default_rng(tohum); sonuc = []
    for i in range(0, len(x28), parca):
        b = np.stack([cv2.resize(g, (boyut, boyut), interpolation=cv2.INTER_CUBIC) for g in x28[i:i + parca]]) > 100
        for s in incelt(b):
            d = int(rng.integers(8, 13))
            g = cv2.dilate(s * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
            sonuc.append(mnist_formatina_getir(cv2.GaussianBlur(g, (0, 0), 0.8)))
    return np.stack(sonuc)


def veriler(deneme):
    q = npz_yukle("qmnist.npz")
    tr, val = dogrulama_ayir(len(q["x_train"]))
    d = npz_yukle("dokunmatik.npz")
    ayrim = pd.read_csv(os.path.join(CIKTI, "hafta4_dokunmatik_kisi_ayrimi.csv"), encoding="utf-8-sig")
    kume = lambda ad: np.isin(d["kisi"], ayrim[ayrim.kume == ad].kisi)
    dkisi = np.random.default_rng(0).permutation(np.sort(ayrim[ayrim.kume == "dogrulama"].kisi.values))
    d_egitim, d_esik = np.isin(d["kisi"], dkisi[:26]), np.isin(d["kisi"], dkisi[26:])
    v = rd6.rakam_olmayanlar(True) if deneme else rakam_olmayanlar_h9()
    benzer_e = np.isin(v["emnist_egitim_harf"], list(rd6.RAKAMA_BENZEYEN))
    benzer_t = np.isin(v["emnist_test_harf"], list(rd6.RAKAMA_BENZEYEN))
    rng = np.random.default_rng(0)                       # 6. haftadaki ayrimla ayni
    e_idx = rng.permutation(np.flatnonzero(~benzer_e)); e_val, e_tr = e_idx[: len(e_idx) // 5], e_idx[len(e_idx) // 5:]
    q_idx = rng.permutation(np.flatnonzero(~np.isin(v["qd_egitim_ad"], QD_CIKARILAN)))
    q_val, q_tr = q_idx[: len(q_idx) // 5], q_idx[len(q_idx) // 5:]
    if deneme:
        tr = tr[:4000]; e_tr = e_tr[:2000]
    onbellek = os.path.join(VERI, "rakam_degil_h9_cizgi_stili.npz")
    if os.path.exists(onbellek) and not deneme:
        o = np.load(onbellek); q_stil, e_stil, ev_stil = o["qmnist"], o["emnist"], o["emnist_val"]
    else:
        print("   taranmis goruntuler cizgi bicimine cevriliyor..."); t0 = time.time()
        q_stil, e_stil = cizgi_stili(q["x_train"][tr], 1), cizgi_stili(v["emnist_egitim_x"][e_tr], 2)
        ev_stil = cizgi_stili(v["emnist_egitim_x"][e_val], 3)
        print(f"   {len(q_stil) + len(e_stil) + len(ev_stil)} goruntu ({time.time() - t0:.0f} sn)")
        if not deneme:
            np.savez_compressed(onbellek, qmnist=q_stil, emnist=e_stil, emnist_val=ev_stil)
    x_rakam = np.concatenate([q["x_train"][tr], q_stil] + [d["x"][d_egitim]] * 5)      # dokunmatik ornekler 5 kez
    x_degil = np.concatenate([v["emnist_egitim_x"][e_tr], e_stil, v["qd_egitim_x"][q_tr]])
    egitim = (np.concatenate([x_rakam, x_degil]), np.r_[np.zeros(len(x_rakam)), np.ones(len(x_degil))].astype(np.int64))
    dogrulama = {"rakam": d["x"][d_esik], "rakam_y": d["y"][d_esik], "qmnist_rakam": q["x_train"][val],
                 "degil": np.concatenate([v["emnist_egitim_x"][e_val], ev_stil, v["qd_egitim_x"][q_val]]),
                 "kisi": {"egitim": int(len(dkisi[:26])), "esik": int(len(dkisi[26:]))}}
    rakam = {"Dokunmatik test": (d["x"][kume("test")], d["y"][kume("test")]), "MNIST test": (q["x_test10k"], q["y_test10k"])}
    if os.path.exists(os.path.join(VERI, "toplanan.npz")):
        t = np.load(os.path.join(VERI, "toplanan.npz"), allow_pickle=True)
        rakam["Toplanan veri"] = (t["x"], t["y"])
    degil = {"EMNIST harfleri (rakama benzeyenler hariç)": v["emnist_test_x"][~benzer_t],
             "Quick, Draw! (görülmemiş 3 kategori)": v["qd_test_x"],
             "Quick, Draw! (6. haftanın görülmemiş 8 kategorisi, 300 çizim)": np.load(os.path.join(CIKTI, "hafta6_ornek_rakam_degil.npz"))["x"][300:600],
             "EMNIST harfleri (rakama benzeyenler)": v["emnist_test_x"][benzer_t]}
    ayrinti = {"harf": v["emnist_test_harf"], "harf_x": v["emnist_test_x"], "qd_ad": v["qd_test_ad"], "qd_x": v["qd_test_x"]}
    return egitim, dogrulama, rakam, degil, ayrinti


def kullanici_testi(yollar):
    """Kullanici testindeki gercek cizimler: (rakamlar, etiketler, kisiler), (rakam olmayanlar, kisiler)"""
    if not yollar:
        return None
    kt = importlib.import_module("12_kullanici_testi")
    rx, ry, rk, dx, dk = [], [], [], [], []
    for k in kt.kayitlari_oku(yollar):
        for o in k["ornekler"]:
            rx.append(np.array(o["goruntu"], np.uint8).reshape(28, 28)); ry.append(int(o["hedef"])); rk.append(k["katilimci_no"])
        for o in k["rakam_degil"]:
            dx.append(np.array(o["goruntu"], np.uint8).reshape(28, 28)); dk.append(k["katilimci_no"])
    return {"rakam": (np.stack(rx), np.array(ry), np.array(rk)), "degil": (np.stack(dx), np.array(dk))}


# ----------------------------------------------------------------------------------------------- egitim
def egit(tohum, x, y, dogrulama, epoch=10, parti=128):
    """4. haftadaki ayarlar (Adam 0,001, 128'lik parti, 10 epoch). En iyi epoch dogrulamada %2 yanlis rette en cok
    rakam olmayani reddeden epochtur."""
    model = baslangic(RakamDedektoru, tohum)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(tohum)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    en_iyi, en_iyi_durum = -1, None
    for _ in range(epoch):
        model.train()
        sira = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(sira), parti):
            idx = sira[i:i + parti]
            kayip = F.cross_entropy(model(kayan_nokta(xt[idx])), yt[idx])
            opt.zero_grad(); kayip.backward(); opt.step()
        pr = degil_olasiligi_torch(model, dogrulama["rakam"]); pd_ = degil_olasiligi_torch(model, dogrulama["degil"])
        ret = float((pd_ > np.quantile(pr, 1 - TOPLAM_RET)).mean())
        if ret > en_iyi:
            en_iyi, en_iyi_durum = ret, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(en_iyi_durum); model.eval()
    return model


def degil_olasiligi_torch(model, x_u8, parti=4096):
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(x_u8)
        z = torch.cat([model(kayan_nokta(x[i:i + parti])) for i in range(0, len(x), parti)])
    return torch.softmax(z, 1)[:, 1].numpy()


# ----------------------------------------------------------------------------------------------- 8 bitlik modeller
def oturum(yol):
    import onnxruntime as ort
    return ort.InferenceSession(yol, providers=["CPUExecutionProvider"])


def ort_skor(o, x_u8):
    return onnx6.ort_tahmin(o, x_u8.astype(np.float32)[:, None] / 255)


def msp(z):
    e = np.exp(z - z.max(1, keepdims=True)); return (e / e.sum(1, keepdims=True)).max(1)


def degil_olasiligi(z):
    e = np.exp(z - z.max(1, keepdims=True)); return (e / e.sum(1, keepdims=True))[:, 1]


def esikler(m_val, d_val):
    """MSP esigi: dogrulama rakamlarinin %1'i; dedektor esigi: ikisi birlikte %2."""
    t_m = float(np.quantile(m_val, MSP_RET))
    kalan = d_val[m_val >= t_m]
    ek = TOPLAM_RET * len(m_val) - (m_val < t_m).sum()           # dedektorun ek olarak reddedebilecegi sayi
    t_d = float(np.sort(kalan)[::-1][int(max(ek, 0))]) if ek >= 1 else 1.0
    return t_m, t_d


def ret(m, d, t_m, t_d):
    return (m < t_m) | (d > t_d)


def kisi_bazinda_ga(dogru, kisi, n=10000, tohum=0):
    """Kisi bazinda yeniden ornekleme ile oranin %95 guven araligi."""
    rng = np.random.default_rng(tohum); kisiler = np.unique(kisi)
    gruplar = [dogru[kisi == k] for k in kisiler]
    s = [np.concatenate([gruplar[i] for i in rng.integers(len(gruplar), size=len(gruplar))]).mean() for _ in range(n)]
    return [round(100 * float(np.quantile(s, 0.025)), 1), round(100 * float(np.quantile(s, 0.975)), 1)]


# ----------------------------------------------------------------------------------------------- olcum
def olc(rakam_oturumu, dedektor_oturumu, t_m, t_d, rakam, degil, gercek):
    s = {}
    for k, (x, y) in rakam.items():
        z = ort_skor(rakam_oturumu, x); r = ret(msp(z), degil_olasiligi(ort_skor(dedektor_oturumu, x)), t_m, t_d)
        p = z.argmax(1)
        s[f"{k}|yanlis_ret_%"] = 100 * float(r.mean())
        s[f"{k}|dogruluk_%"] = 100 * float((p == y).mean())
        s[f"{k}|kabul_edilenlerde_dogruluk_%"] = 100 * float((p[~r] == y[~r]).mean())
    for k, x in degil.items():
        s[f"{k}|ret_%"] = 100 * float(ret(msp(ort_skor(rakam_oturumu, x)), degil_olasiligi(ort_skor(dedektor_oturumu, x)), t_m, t_d).mean())
    if gercek:
        x, y, kisi = gercek["rakam"]
        z = ort_skor(rakam_oturumu, x); r = ret(msp(z), degil_olasiligi(ort_skor(dedektor_oturumu, x)), t_m, t_d)
        s["Kullanıcı testi rakamları|yanlis_ret_%"] = 100 * float(r.mean())
        s["Kullanıcı testi rakamları|kabul_edilenlerde_dogruluk_%"] = 100 * float((z.argmax(1)[~r] == y[~r]).mean())
        x, kisi_d = gercek["degil"]
        s["Kullanıcı testi rakam olmayanları|ret_%"] = 100 * float(
            ret(msp(ort_skor(rakam_oturumu, x)), degil_olasiligi(ort_skor(dedektor_oturumu, x)), t_m, t_d).mean())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kayitlar", nargs="*", help="kullanici testi kayitlari (Drive'dan indirilen zip ya da klasor)")
    ap.add_argument("--deneme", action="store_true", help="internetsiz deneme: sentetik veri, 2 tohum, 2 epoch")
    args = ap.parse_args()
    tohumlar, epoch = (TOHUMLAR[:2], 2) if args.deneme else (TOHUMLAR, 10)
    t_bas = time.time()
    egitim, dogrulama, rakam, degil, ayrinti = veriler(args.deneme)
    gercek = kullanici_testi([os.path.abspath(y) for y in args.kayitlar])
    print(f"Egitim: {int((egitim[1] == 0).sum())} rakam, {int((egitim[1] == 1).sum())} rakam olmayan cizim")
    if gercek:
        print(f"Kullanici testi: {len(gercek['rakam'][0])} rakam, {len(gercek['degil'][0])} rakam olmayan cizim")

    uygulama = oturum(os.path.join(ONNX, "secilen_int8.onnx"))
    bilgi = json.load(open(os.path.join(ONNX, "bilgi.json"), encoding="utf-8"))
    os.makedirs(os.path.join(MODELLER, "hafta9"), exist_ok=True)
    kalibrasyon = (egitim[0][np.random.default_rng(0).choice(len(egitim[0]), 512, replace=False)].astype(np.float32)[:, None] / 255)

    # --- once: 6. haftadaki uyari (yalnizca MSP, esik 0,9616) ve ayni %2 dogrulama yanlis retinde yalnizca MSP
    m_val = msp(ort_skor(uygulama, dogrulama["rakam"]))
    satirlar = []
    for ad, t_m in (("6. hafta (yalnızca MSP, eşik 0,9616)", ESIK6),
                    ("Yalnızca MSP, doğrulamada %2 yanlış ret", float(np.quantile(m_val, TOPLAM_RET)))):
        s = olc_msp(uygulama, t_m, rakam, degil, gercek)
        s.update({"yontem": ad, "tohum": "-", "msp_esik": t_m, "dedektor_esik": None}); satirlar.append(s)
        print(ad, {k: round(v, 1) for k, v in s.items() if isinstance(v, float) and "%" in k})

    # --- dedektor, 5 tohum
    for tohum in tohumlar:
        t0 = time.time()
        model = egit(tohum, *egitim, dogrulama, epoch)
        yol = os.path.join(MODELLER, "hafta9", f"dedektor_t{tohum}.onnx"); yol8 = yol.replace(".onnx", "_int8.onnx")
        onnx6.onnx_yaz(model, yol); onnx6.int8_yaz(yol, yol8, kalibrasyon)
        ded = oturum(yol8)
        t_m, t_d = esikler(m_val, degil_olasiligi(ort_skor(ded, dogrulama["rakam"])))
        s = olc(uygulama, ded, t_m, t_d, rakam, degil, gercek)
        s.update({"yontem": "Rakam dedektörü + MSP", "tohum": tohum, "msp_esik": t_m, "dedektor_esik": t_d}); satirlar.append(s)
        print(f"tohum {tohum} ({time.time() - t0:.0f} sn):", {k: round(v, 1) for k, v in s.items() if isinstance(v, float) and "%" in k}, flush=True)
        if tohum == UYGULAMA_TOHUMU:
            torch.save(model.state_dict(), os.path.join(MODELLER, "hafta9", "dedektor_uygulama.pt"))
            uygulama_ded = (yol8, t_m, t_d)
    t = pd.DataFrame(satirlar)
    t.to_csv(os.path.join(CIKTI, "hafta9_rakam_degil_tohumlar.csv"), index=False, encoding="utf-8-sig")

    # --- uygulamaya alinan dedektor (tohum 42): butun modeller icin esikler ve ayrintilar
    yol8, t_m, t_d = uygulama_ded
    import shutil
    hedef_klasor = ONNX
    if args.deneme:                      # deneme uygulamanin dosyalarina dokunmaz
        hedef_klasor = os.path.join(MODELLER, "hafta9", "deneme"); os.makedirs(hedef_klasor, exist_ok=True)
    shutil.copy(yol8, os.path.join(hedef_klasor, DEDEKTOR))
    ded = oturum(os.path.join(hedef_klasor, DEDEKTOR))
    d_val = degil_olasiligi(ort_skor(ded, dogrulama["rakam"]))
    for dosya, b in bilgi.items():
        if b.get("yardimci"):
            continue
        mv = msp(ort_skor(oturum(os.path.join(ONNX, dosya)), dogrulama["rakam"]))
        tm, td = esikler(mv, d_val)
        b["rakam_degil"] = {"yontem": "msp+dedektor", "esik": round(tm, 6), "dedektor": DEDEKTOR, "dedektor_esik": round(td, 6),
                            "dogrulama_yanlis_ret": TOPLAM_RET, "msp_tek_basina": MSP_RET}
    bilgi[DEDEKTOR] = {"model": "Rakam dedektörü (LeNet-5 benzeri, 2 çıkış)", "kisa_ad": "dedektor", "yardimci": True,
                       "parametre": int(sum(p.numel() for p in RakamDedektoru().parameters())), "sayi_bicimi": "8 bit (int8)",
                       "dosya_KB": round(os.path.getsize(os.path.join(hedef_klasor, DEDEKTOR)) / 1024, 1), "tohum": UYGULAMA_TOHUMU}
    with open(os.path.join(hedef_klasor, "bilgi.json"), "w", encoding="utf-8") as f:
        json.dump(bilgi, f, ensure_ascii=False, indent=2)

    # harf ve kategori bazinda ret, kullanici testinde kisi bazinda guven araliklari
    m_h = msp(ort_skor(uygulama, ayrinti["harf_x"])); d_h = degil_olasiligi(ort_skor(ded, ayrinti["harf_x"]))
    m_q = msp(ort_skor(uygulama, ayrinti["qd_x"])); d_q = degil_olasiligi(ort_skor(ded, ayrinti["qd_x"]))
    esik6 = ESIK6
    ay = [{"grup": "Harf", "ad": h, "rakama_benzer": h in rd6.RAKAMA_BENZEYEN, "n": int((ayrinti["harf"] == h).sum()),
           "ret_once_%": 100 * float((m_h[ayrinti["harf"] == h] < esik6).mean()),
           "ret_simdi_%": 100 * float(ret(m_h, d_h, t_m, t_d)[ayrinti["harf"] == h].mean())} for h in sorted(set(ayrinti["harf"]))]
    ay += [{"grup": "Quick, Draw!", "ad": k, "rakama_benzer": False, "n": int((ayrinti["qd_ad"] == k).sum()),
            "ret_once_%": 100 * float((m_q[ayrinti["qd_ad"] == k] < esik6).mean()),
            "ret_simdi_%": 100 * float(ret(m_q, d_q, t_m, t_d)[ayrinti["qd_ad"] == k].mean())} for k in sorted(set(ayrinti["qd_ad"]))]
    pd.DataFrame(ay).to_csv(os.path.join(CIKTI, "hafta9_rakam_degil_ayrinti.csv"), index=False, encoding="utf-8-sig")
    ozet = {"uygulama_tohumu": UYGULAMA_TOHUMU, "msp_esik": t_m, "dedektor_esik": t_d, "dedektor_KB": bilgi[DEDEKTOR]["dosya_KB"],
            "dogrulama_hedefi": {"msp_tek_basina": MSP_RET, "toplam": TOPLAM_RET},
            "sure_dk": round((time.time() - t_bas) / 60, 1)}
    if gercek:
        x, y, kisi = gercek["rakam"]
        z = ort_skor(uygulama, x); r_simdi = ret(msp(z), degil_olasiligi(ort_skor(ded, x)), t_m, t_d); r_once = msp(z) < esik6
        xd, kd = gercek["degil"]
        rd_simdi = ret(msp(ort_skor(uygulama, xd)), degil_olasiligi(ort_skor(ded, xd)), t_m, t_d); rd_once = msp(ort_skor(uygulama, xd)) < esik6
        ozet["kullanici_testi"] = {
            "kisi": int(len(np.unique(kisi))), "rakam": int(len(y)), "rakam_olmayan": int(len(xd)),
            "once": {"rakam_olmayan_ret_%": round(100 * float(rd_once.mean()), 1), "ga": kisi_bazinda_ga(rd_once, kd),
                     "rakam_yanlis_ret_%": round(100 * float(r_once.mean()), 1), "ga_yanlis_ret": kisi_bazinda_ga(r_once, kisi)},
            "simdi": {"rakam_olmayan_ret_%": round(100 * float(rd_simdi.mean()), 1), "ga": kisi_bazinda_ga(rd_simdi, kd),
                      "rakam_yanlis_ret_%": round(100 * float(r_simdi.mean()), 1), "ga_yanlis_ret": kisi_bazinda_ga(r_simdi, kisi),
                      "kabul_edilenlerde_dogruluk_%": round(100 * float((z.argmax(1)[~r_simdi] == y[~r_simdi]).mean()), 2)},
            "reddedilmeyen_rakam_olmayanlar": int((~rd_simdi).sum())}
    with open(os.path.join(CIKTI, "hafta9_rakam_degil.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=1)
    sekil_ciz(t)
    print(json.dumps(ozet, ensure_ascii=False, indent=1))


def olc_msp(rakam_oturumu, t_m, rakam, degil, gercek):
    """Yalnizca MSP ile (dedektor yok) ayni olcumler."""
    class Sifir:
        def run(self, _, f):
            return [np.tile([[10.0, 0.0]], (len(f["giris"]), 1)).astype(np.float32)]
    return olc(rakam_oturumu, Sifir(), t_m, 1.0, rakam, degil, gercek)


def sekil_ciz(t):
    """Yontemlerin karsilastirilmasi: rakam olmayanlarda ret ve rakamlarda yanlis ret (cubuk: 5 tohumun ortalamasi,
    nokta: tohumlar). Uc yontem sirali oldugu icin tek renk tonunun acik-koyu adimlari kullanilir."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    kollar = [("EMNIST harfleri (rakama benzeyenler hariç)|ret_%", "Harfler"),
              ("Quick, Draw! (görülmemiş 3 kategori)|ret_%", "Quick, Draw!\ngörülmemiş 3"),
              ("Quick, Draw! (6. haftanın görülmemiş 8 kategorisi, 300 çizim)|ret_%", "Quick, Draw!\n6. haftanın 8'i"),
              ("Kullanıcı testi rakam olmayanları|ret_%", "Kullanıcı\ntesti")]
    kollar2 = [("Dokunmatik test|yanlis_ret_%", "Dokunmatik\ntest"), ("Toplanan veri|yanlis_ret_%", "Toplanan\nveri"),
               ("Kullanıcı testi rakamları|yanlis_ret_%", "Kullanıcı\ntesti")]
    renk = {"6. hafta (yalnızca MSP, eşik 0,9616)": "#84B9F3", "Yalnızca MSP, doğrulamada %2 yanlış ret": "#2370CD",
            "Rakam dedektörü + MSP": "#0E3D7E"}
    etiket = {"6. hafta (yalnızca MSP, eşik 0,9616)": "6. hafta: yalnızca MSP",
              "Yalnızca MSP, doğrulamada %2 yanlış ret": "Yalnızca MSP, %2 eşik",
              "Rakam dedektörü + MSP": "Dedektör + MSP (5 tohum)"}
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.75), gridspec_kw={"width_ratios": [4, 3]})
    for a, kk, baslik, sinir, hedef, adim in ((axs[0], kollar, "Rakam olmayanlarda ret (%)", 100, 80, 20),
                                              (axs[1], kollar2, "Gerçek rakamlarda yanlış ret (%)", 14, 5, 2)):
        for i, (kol, ad) in enumerate(kk):
            if kol not in t:
                continue
            for j, (y, r) in enumerate(renk.items()):
                d = t[t.yontem == y][kol].values; x = i + (j - 1) * 0.26
                a.bar(x, d.mean(), 0.24, color=r, zorder=2, edgecolor="white", linewidth=0.6)
                if len(d) > 1:
                    a.scatter(np.full(len(d), x), d, s=6, color="#F2A600", edgecolor="#191919", linewidth=0.3, zorder=3)
                    a.text(x, d.max() + sinir * 0.02, f"{d.mean():.1f}".replace(".", ","), ha="center", va="bottom",
                           fontsize=6, color="#191919")
        a.set_axisbelow(True); a.axhline(hedef, color="#C0392B", ls="--", lw=0.8, zorder=1.5)
        a.set_xticks(range(len(kk))); a.set_xticklabels([ad for _, ad in kk], fontsize=6.5)
        a.set_ylim(0, sinir * 1.07); a.set_yticks(range(0, sinir + 1, adim)); a.tick_params(axis="y", labelsize=6.5)
        a.set_xlim(-0.5, len(kk) - 0.5); a.set_title(baslik, fontsize=7.5, loc="left")
        a.grid(axis="y", color="#E5E5E5", lw=0.5, zorder=0)
        for k in ("top", "right"):
            a.spines[k].set_visible(False)
    tut = [Patch(color=r, label=etiket[y]) for y, r in renk.items()]
    tut.append(Line2D([], [], marker="o", ls="", markersize=3, markerfacecolor="#F2A600", markeredgecolor="#191919",
                      markeredgewidth=0.3, label="tek tek tohumlar"))
    tut.append(Line2D([], [], color="#C0392B", ls="--", lw=0.8, label="H5 hedefi"))
    fig.legend(handles=tut, loc="lower center", ncol=5, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    fig.savefig(os.path.join(CIKTI, "sekil_hafta9_rakam_degil.png"), dpi=220); plt.close(fig)


if __name__ == "__main__":
    main()
