"""
8. hafta: kullanici testinde gorulen iki sorun icin yapilan duzeltmelerin olcumu

1) Sayi/islem okuma. Telefonda sikisik yazilan rakamlar tek sembol sayiliyordu (birbirine degen "60", 7'nin
   cizgisi yandaki 6'ya degen "76"), parmakla cizilen titrek arti ve carpi isaretleri rakam saniliyordu. Sembollere
   ayirma kurallari (uygulama_sablon.html, SayiOkuma.ayniSembol ve isaret) degistirildi. Kurallar talimatin ilk
   surumunu goren 13 katilimcinin yazilariyla ayarlandi; son 6 katilimcinin yazilari ayarda kullanilmadi.
   Olcum (uygulamanin kendisiyle, Chromium):
     - kullanici testinde kaydedilen 76 sayi ve islem (Drive'daki test kayitlarindan okunur, kayitlar depoda
       yoktur). Islemin yerine sonucunu yazan katilimcilarin 4 islemi sayilmaz.
     - 7. haftadaki 630 hazirlanan sayi ve islem (ayni tohum, 2026)
     - 2.800 tek rakam (dokunmatik test kumesinden 60 kisi x her rakamdan 3 + toplanan verinin tamami): birden
       fazla sembole bolunen sayisi

2) Fotograftan okuma. Yazi (cumle) olan bir fotografta harfler de rakam diye okunuyordu. Artik "emin degil"
   parcasi gercek rakamlarda beklenenden cok fazla olan satirlar yazi sayilip okunmuyor (fotograf_okuma.py,
   yazi_satirlari; uygulamada yaziSatirlari). Olcum (Python ile; uygulamadaki sonucun ayni oldugu ayrica bakilir):
     - el yazisi harf fotograflari: 6. hafta ciktisindaki gercek EMNIST harfleri (cikti/hafta6_ornek_rakam_degil.npz,
       ilk 300 ornek). Kurali denerken ilk 150 harf kullanildi, burada son 150 harf ve baska bir tohum kullanilir.
     - basili yazi fotograflari: Turkce cumleler, bilgisayardaki yazi tipleriyle
     - karisik: bir satir rakam (MNIST test) + 1-2 satir yazi; yalnizca rakam satiri okunmali
     - 7. haftadaki rakam fotograflari (100 hazir + 40 zor): duzeltmeden once ve sonra ayni okunmali
Calistirma (proje klasorunden, once 7_uygulama_olustur.py):
    python testler/hafta8_duzeltme_testi.py <Drive'dan indirilen zip ya da klasor>
"""
import base64
import importlib
import json
import os
import sys
import tempfile

import cv2
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK); sys.path.insert(0, os.path.join(KOK, "testler"))
from ortak import CIKTI  # noqa: E402
import hazir_testler as ht  # noqa: E402
from hafta7_testi import ORT_ADRES, bos_port, sunucuyu_baslat, sayi_ogeleri  # noqa: E402

TOHUM = 2
CUMLELER = ["Bugün derste yapay sinir ağlarını konuştuk.", "Ödevi cuma gününe kadar teslim etmeliyiz.",
            "Hocanın anlattığı konu biraz karışıktı ama", "sonra örneklerle daha iyi anladım.",
            "Market listesi: süt, ekmek, peynir, domates", "Yarın sabah erkenden yola çıkacağız.",
            "Toplantı notları ve yapılacak işler", "Kitabın ikinci bölümünü okumayı unutma.",
            "Rakam tanıma uygulamasını telefonda denedim.", "Fotoğraftaki yazıları okuyabiliyor mu?",
            "Akşam yemeğinde mercimek çorbası vardı.", "Haftaya sınav var, çalışmaya başlamalıyım.",
            "Lütfen kapıyı kapatmayı unutmayın.", "Proje raporunu birlikte gözden geçirelim.",
            "Kalem, defter ve silgi çantada.", "Hava bugün oldukça soğuk ve rüzgârlı.",
            "Bu sayfada yalnızca yazı bulunuyor.", "Görüşmek üzere, iyi çalışmalar dilerim."]
# Linux'ta DejaVu ve Carlito/Caladea, Windows'ta Arial, Times, Calibri, Cambria, Verdana (Pillow Windows'un yazi tipi
# klasorune de bakar). Bulunamayan atlanir.
YAZI_TIPLERI = ["DejaVuSans.ttf", "DejaVuSerif.ttf", "Carlito-Regular.ttf", "Caladea-Regular.ttf", "DejaVuSans-Bold.ttf",
                "FreeSerif.ttf", "DejaVuSansCondensed-Oblique.ttf", "arial.ttf", "times.ttf", "calibri.ttf",
                "cambria.ttc", "verdana.ttf", "arialbd.ttf"]
YAZI_KLASORLERI = ["", "/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/truetype/crosextra/",
                   "/usr/share/fonts/truetype/freefont/"]


def sade(m):
    return str(m).replace(" ", "").replace("-", "−").replace("*", "×").replace("x", "×")


def islem_sonucu(metin):
    p = metin.replace("−", "-").replace("×", "*").split(); t = [int(p[0])]
    for i in range(1, len(p), 2):
        x = int(p[i + 1])
        if p[i] == "*":
            t[-1] *= x
        else:
            t += [p[i], x]
    s = t[0]
    for i in range(1, len(t), 2):
        s = s + t[i + 1] if t[i] == "+" else s - t[i + 1]
    return str(s)


def oran(liste):
    return {"dogru": int(sum(liste)), "toplam": len(liste), "%": round(100 * sum(liste) / max(len(liste), 1), 1)}


# ------------------------------------------------------------------------------- yazi fotograflari
def yazi_tipleri():
    from PIL import ImageFont
    bulunan = []
    for ad in YAZI_TIPLERI:
        for k in YAZI_KLASORLERI:
            try:
                ImageFont.truetype(k + ad, 20); bulunan.append(k + ad); break
            except OSError:
                continue
    if not bulunan:
        raise SystemExit("Basili yazi icin bir yazi tipi bulunamadi")
    return bulunan


def isikla(yog, rng):
    """hazir_testler.fotograf_ornegi'deki kagit, murekkep, isik, donme ve gurultu adimlari (ayni araliklar)."""
    H, W = yog.shape
    kagit = np.array([rng.uniform(205, 245), rng.uniform(205, 240), rng.uniform(200, 235)], np.float32)
    murekkep = np.array([rng.uniform(15, 70), rng.uniform(15, 60), rng.uniform(20, 90)], np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    isik = 1 - rng.uniform(0.05, 0.25) * ((np.cos(a) * xx / W + np.sin(a) * yy / H) + 1) / 2
    isik *= 1 - rng.uniform(0.05, 0.2) * (((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2) * 2)
    if rng.random() < 0.5:
        kenar = rng.uniform(0.2, 0.8) * W
        golge = 1 / (1 + np.exp(-(xx - kenar) / (0.03 * W)))
        isik *= 1 - rng.uniform(0.15, 0.35) * (golge if rng.random() < 0.5 else 1 - golge)
    yog = yog * rng.uniform(0.85, 1.0)
    img = (kagit[None, None] * (1 - yog[..., None]) + murekkep[None, None] * yog[..., None]) * isik[..., None]
    d = rng.uniform(-0.025, 0.025, (4, 2)) * [W, H]
    k = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(k, (k + d).astype(np.float32))
    R = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-3, 3), 1.0)
    img = cv2.warpPerspective(img, np.vstack([R, [0, 0, 1]]) @ M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.4))
    img = img + rng.normal(0, rng.uniform(2, 7), img.shape)
    ok, jpg = cv2.imencode(".jpg", img.clip(0, 255).astype(np.uint8)[..., ::-1].copy(),
                           [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 91))])
    return jpg.tobytes()


def el_satiri(rng, h, harfler):
    """kelimeler halinde el yazisi harfler: kelime icinde dar, kelimeler arasinda genis bosluk"""
    parcalar = []
    for kel in range(int(rng.integers(2, 5))):
        for j in range(int(rng.integers(2, 7))):
            p = ht._rakam_mnist(harfler[rng.integers(len(harfler))], int(h * rng.uniform(0.85, 1.1)), rng)
            parcalar.append((p, rng.uniform(0.05, 0.25) * h if j else (rng.uniform(0.6, 1.0) * h if kel else 0)))
    return parcalar


def rakam_satiri(rng, h, xm, ym):
    parcalar, metin = [], ""
    for j in range(int(rng.integers(3, 8))):
        r = int(rng.integers(10)); s = np.flatnonzero(ym == r)
        parcalar.append((ht._rakam_mnist(xm[s[rng.integers(len(s))]], int(h * rng.uniform(0.9, 1.1)), rng),
                         rng.uniform(0.25, 0.6) * h if j else 0))
        metin += str(r)
    return parcalar, metin


def basili_satir(h, yazi_tipi, cumle):
    """basili cumle, buyuk harf yuksekligi yaklasik h piksel"""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(yazi_tipi, int(h / 0.72))
    x0, y0, x1, y1 = f.getbbox(cumle)
    im = Image.new("L", (x1 - x0 + 4, y1 - y0 + 4), 0)
    ImageDraw.Draw(im).text((2 - x0, 2 - y0), cumle, fill=255, font=f)
    return [(np.asarray(im, np.float32) / 255, 0)]


def fotograf(turler, rng, harfler, xm, ym, tipler):
    """turler: satir turleri ('el', 'basili', 'rakam'). Donus: (jpeg, beklenen metin)"""
    W = int(rng.integers(1100, 1601)); H = int(W * rng.uniform(0.55, 0.8))
    yog = np.zeros((H, W), np.float32)
    h = int(rng.integers(45, 110)); tip = tipler[rng.integers(len(tipler))]
    satirlar, beklenen = [], []
    for t in turler:
        if t == "el":
            satirlar.append(el_satiri(rng, h, harfler))
        elif t == "basili":
            satirlar.append(basili_satir(int(h * rng.uniform(0.5, 0.8)), tip, CUMLELER[rng.integers(len(CUMLELER))]))
        else:
            p, m = rakam_satiri(rng, h, xm, ym); satirlar.append(p); beklenen.append(m)
    for _ in range(6):                    # sigmayan satirlar kucultulur
        gen = max(sum(p.shape[1] + b for p, b in s) for s in satirlar)
        yuk = sum(max(p.shape[0] for p, _ in s) * 1.5 for s in satirlar)
        o = min(0.9 * W / gen, 0.85 * H / yuk, 1.0)
        if o >= 0.999:
            break
        satirlar = [[(cv2.resize(p, (max(2, int(p.shape[1] * o)), max(2, int(p.shape[0] * o))), interpolation=cv2.INTER_AREA),
                      b * o) for p, b in s] for s in satirlar]
    y = (H - sum(max(p.shape[0] for p, _ in s) * 1.5 for s in satirlar)) / 2
    for s in satirlar:
        sh = max(p.shape[0] for p, _ in s); gen = sum(p.shape[1] + b for p, b in s)
        x = (W - gen) / 2 + rng.normal(0, 0.02 * W)
        for p, b in s:
            x += b
            yi = int(max(3, min(H - p.shape[0] - 3, y + (sh - p.shape[0]) * (0.5 if p.shape[0] < sh else 0) + rng.normal(0, 0.03 * sh))))
            xi = int(max(3, min(W - p.shape[1] - 3, x)))
            yog[yi:yi + p.shape[0], xi:xi + p.shape[1]] = np.maximum(yog[yi:yi + p.shape[0], xi:xi + p.shape[1]], p)
            x += p.shape[1]
        y += sh * 1.5
    return isikla(yog, rng), "\n".join(beklenen)


def yazi_fotograflari(n, tohum):
    """her turden n fotograf: el yazisi harf (1-3 satir), basili yazi (1-5 satir), rakam + yazi karisik"""
    rng = np.random.default_rng(tohum)
    harfler = np.load(os.path.join(CIKTI, "hafta6_ornek_rakam_degil.npz"))["x"][150:300]   # gercek EMNIST harfleri
    q = np.load(os.path.join(KOK, "veri", "qmnist.npz")); xm, ym = q["x_test10k"], q["y_test10k"]
    tipler = yazi_tipleri()
    sonuc = {"el_yazisi": [], "basili": [], "karisik": []}
    for _ in range(n):
        sonuc["el_yazisi"].append(fotograf(["el"] * int(rng.integers(1, 4)), rng, harfler, xm, ym, tipler))
        sonuc["basili"].append(fotograf(["basili"] * int(rng.integers(1, 6)), rng, harfler, xm, ym, tipler))
        tur = ["rakam"] + [("el" if rng.random() < 0.5 else "basili") for _ in range(int(rng.integers(1, 3)))]
        rng.shuffle(tur)
        sonuc["karisik"].append(fotograf(tur, rng, harfler, xm, ym, tipler))
    return sonuc, tipler


# ------------------------------------------------------------------------------- olcum
def gercek_yazilar(yollar):
    """kullanici testi kayitlarindaki sayi ve islemler (12_kullanici_testi.py ile ayni kayitlar)"""
    kt = importlib.import_module("12_kullanici_testi")
    gercek = []
    for k in kt.kayitlari_oku(yollar):
        for x in k["sayilar"]:
            v = json.loads(x["vuruslar"]) if isinstance(x["vuruslar"], str) else x["vuruslar"]
            if x.get("hedef") and v:
                gercek.append({"talimat": k.get("talimat_surumu", 1), "tur": x["tur"], "hedef": x["hedef"],
                               "okunan_testte": x.get("okunan") or "", "vuruslar": v})
    return gercek


def sayi_olcumu(s, motor, gercek):
    dk, tk = ht.dokunmatik_kisiler(), ht.toplanan_kisiler()
    hazir = sayi_ogeleri(dk, tk)
    tekler = [v for k in list(dk.values())[:60] for r in k.values() for v in r[:3]] + [v for k in tk.values() for r in k.values() for v in r]
    oku = "async ([vs, m]) => { const r = []; for (const v of vs) r.push((await Uygulama.sayiOku(v, m)).metin); return r; }"
    g_ok = s.evaluate(oku, [[o["vuruslar"] for o in gercek], motor])
    h_ok = []
    for i in range(0, len(hazir), 100):
        h_ok += s.evaluate(oku, [[o["vuruslar"] for o in hazir[i:i + 100]], motor])
    n = []
    for i in range(0, len(tekler), 500):
        n += s.evaluate("v => v.map(x => SayiOkuma.grupla(x).length)", tekler[i:i + 500])
    sonuc = {}
    gecerli = [(o, x) for o, x in zip(gercek, g_ok)
               if not (o["tur"] == "islem" and sade(o["okunan_testte"]) == islem_sonucu(o["hedef"]))]
    for ad, secim in (("tumu", lambda o: True), ("ilk_13_katilimci_ayar", lambda o: o["talimat"] == 1),
                      ("son_6_katilimci_ayarda_kullanilmadi", lambda o: o["talimat"] != 1)):
        for tur in ("sayi", "islem"):
            k = [(o, x) for o, x in gecerli if secim(o) and o["tur"] == tur]
            sonuc[f"{ad}_{tur}"] = {"testte": oran([sade(o["okunan_testte"]) == sade(o["hedef"]) for o, x in k]),
                                    "simdi": oran([sade(x) == sade(o["hedef"]) for o, x in k])}
    sonuc["hazirlanan_630"] = oran([sade(x) == sade(o["metin"]) for o, x in zip(hazir, h_ok)])
    sonuc["tek_rakam_bolunen"] = {"bolunen": int(sum(x != 1 for x in n)), "toplam": len(n)}
    sonuc["degisen_okumalar"] = [{"hedef": o["hedef"], "testte": o["okunan_testte"], "simdi": x}
                                 for o, x in zip(gercek, g_ok) if sade(x) != sade(o["okunan_testte"])]
    return sonuc


def foto_olcumu(b, adres):
    from fotograf_okuma import FotografOkuyucu
    bilgi = json.load(open(os.path.join(KOK, "onnx", "bilgi.json"), encoding="utf-8"))
    okuyucu = FotografOkuyucu(os.path.join(KOK, "onnx", "secilen_int8.onnx"), bilgi["secilen_int8.onnx"].get("rakam_degil"))
    yazi, tipler = yazi_fotograflari(60, TOHUM)
    kume = dict(yazi)
    kume["rakam_hazir"] = [(j, m) for j, m, k in ht.hazir_fotograflar(100, tohum=TOHUM)]
    kume["rakam_zor"] = [(j, m) for j, m, k, t in ht.zor_fotograflar(10, tohum=TOHUM)]
    gri_js = """([r, W, H]) => { const b = atob(r), rgb = new Uint8Array(b.length);
                for (let i = 0; i < b.length; i++) rgb[i] = b.charCodeAt(i);
                const rgba = new Uint8Array(W * H * 4);
                for (let i = 0; i < W * H; i++) { rgba[4*i] = rgb[3*i]; rgba[4*i+1] = rgb[3*i+1]; rgba[4*i+2] = rgb[3*i+2]; rgba[4*i+3] = 255; }
                return Uygulama.fotografGri(FotografOkuma.griyeCevir(rgba, W * H), W, H, 'ort', rgb); }"""
    sonuc, ayni, toplam, sira, farkli = {"yazi_tipleri": [os.path.basename(t) for t in tipler]}, 0, 0, 0, []
    for ad, liste in kume.items():
        once, simdi, yazi_satiri = [], [], 0
        for jpg, beklenen in liste:
            if sira % 20 == 0:                 # buyuk goruntulerde sayfanin bellegi dolmasin diye yeni sayfa
                if sira:
                    s.close()
                s = b.new_page(); s.goto(adres); s.evaluate("Uygulama.hazir")
            sira += 1
            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            py = okuyucu.gri_oku(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), np.ascontiguousarray(bgr[..., ::-1]))
            js = s.evaluate(gri_js, [base64.b64encode(np.ascontiguousarray(bgr[..., ::-1]).tobytes()).decode(), bgr.shape[1], bgr.shape[0]])
            toplam += 1
            if js["metin"] == py["metin"] and [x["yazi"] for x in js["satirlar"]] == [x["yazi"] for x in py["satirlar"]]:
                ayni += 1
            else:
                kp = [r["kutu"] for x in py["satirlar"] for r in x["rakamlar"]]
                kj = [r["kutu"] for x in js["satirlar"] for r in x["rakamlar"]]
                farkli.append({"kume": ad, "no": len(once), "python": py["metin"], "uygulama": js["metin"], "ayni_kutular": kp == kj,
                               "python_yazi": [x["yazi"] for x in py["satirlar"]], "uygulama_yazi": [x["yazi"] for x in js["satirlar"]]})
            once.append("\n".join(x["metin"] for x in py["satirlar"]))       # yazi satirlari ayiklanmadan
            simdi.append(py["metin"]); yazi_satiri += py["yazi_satiri"]
        print(f"   {ad}: {len(liste)} fotograf okundu", flush=True)
        rakam = lambda m: len(m.replace(" ", "").replace("\n", ""))
        if ad in ("el_yazisi", "basili"):
            sonuc[ad] = {"fotograf": len(liste), "hic_rakam_okunmayan": {"once": sum(rakam(x) == 0 for x in once), "simdi": sum(rakam(x) == 0 for x in simdi)},
                         "okunan_rakam_sayisi": {"once": sum(map(rakam, once)), "simdi": sum(map(rakam, simdi))}}
        else:
            dogru = lambda x, m: x.replace(" ", "") == m.replace(" ", "")
            sonuc[ad] = {"fotograf": len(liste), "tam_dogru": {"once": sum(dogru(x, m) for x, (_, m) in zip(once, liste)),
                                                               "simdi": sum(dogru(x, m) for x, (_, m) in zip(simdi, liste))},
                         "yazi_sayilan_satir": yazi_satiri}
    s.close()
    sonuc["uygulama_python_ayni"] = {"ayni": int(ayni), "toplam": toplam, "farkli": farkli}
    return sonuc


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("kayitlar", nargs="+", help="kullanici testi kayitlari: Drive'dan indirilen zip ya da klasor")
    ap.add_argument("--ort-klasoru", default=None); a = ap.parse_args()
    a.kayitlar = [os.path.abspath(y) for y in a.kayitlar]
    os.chdir(KOK)
    gercek = gercek_yazilar(a.kayitlar)
    print(f"{len(gercek)} sayi ve islem okundu", flush=True)
    from playwright.sync_api import sync_playwright
    from uygulama_testi import yerel_ort
    port = bos_port(); sunucuyu_baslat(port, tempfile.mkdtemp(prefix="geri_bildirim_"))
    with sync_playwright() as p:
        t = p.chromium.launch(executable_path=os.environ.get("CHROMIUM") or None)
        b = t.new_context()
        if a.ort_klasoru:
            b.route(ORT_ADRES + "**", yerel_ort(a.ort_klasoru))
        adres = f"http://127.0.0.1:{port}/"
        s = b.new_page(); s.goto(adres); motor = s.evaluate("Uygulama.hazir")
        sonuc = {"motor": motor, "sayi_islem": sayi_olcumu(s, motor, gercek)}
        s.close()
        sonuc["fotograf_yazi"] = foto_olcumu(b, adres)
        t.close()
    with open(os.path.join(CIKTI, "hafta8_duzeltme.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=1)
    ozet = {k: v for k, v in sonuc["sayi_islem"].items() if k != "degisen_okumalar"}
    print(json.dumps({"sayi_islem": ozet, "fotograf_yazi": sonuc["fotograf_yazi"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
