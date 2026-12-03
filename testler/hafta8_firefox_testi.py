"""
8. hafta: uygulamanin Firefox'ta denenmesi (IOG-07)

Kullanici testinde Firefox ve Edge kullanan katilimci olmadi. Firefox'un motoru (Gecko), Chrome'un (Blink) ve
Safari'nin (WebKit) motorlarindan farklidir. Bu yuzden uygulama Firefox'ta otomatik olarak denenir (Selenium ve
geckodriver). Edge, Chrome ile ayni motoru kullanir; Edge'de ayrica denemek icin Windows'ta Edge gerekir.

Denenenler:
  1) Sayfanin acilmasi ve onnxruntime-web'in yuklenmesi
  2) Tek rakam: dokunmatik test kumesinden 300 cizim tarayicida on islenip tahmin edilir ve Python ile karsilastirilir;
     toplanan verinin 1.000 cizimi uctan uca (onnxruntime-web ve yedek hesaplayici)
  3) Sayi ve islem: 7. haftadaki 630 ornek (Chromium'daki sonucla karsilastirmak icin)
  4) Fotograftan okuma: 7. haftadaki 40 hazir fotograf, Python ile ayni sonuc
  5) Kullanici testi akisi: "?test" ile acilir, fareyle (1280 piksel) ve dokunarak (412 piksel) bastan sona yapilir.
     Adresde kimlik olmadigi icin sonuc dosya olarak indirilir; dosya Kod.gs kurallarina gore denetlenir.
  6) 360, 412, 768 ve 1280 piksel genislikte yatay kaydirma, dugme boyutu ve renk kontrasti (hafta8_testi.py ile
     ayni olcumler)
  7) 9. hafta: "rakam degil" karari (MSP + rakam dedektoru) Python ile ayni mi (hafta9_testi.py'deki ornekler,
     onnxruntime-web ve yedek hesaplayici)
Firefox'ta pencere 500 pikselden dar olamadigi icin 360 ve 412 piksel, sayfanin ayni adresten acilan bir cerceve
(iframe) icinde gosterilmesiyle denenir; sayfa icin ekran genisligi cercevenin genisligidir.

Gerekenler: Firefox, geckodriver ve "pip install selenium". Yollar FIREFOX ve GECKODRIVER ortam degiskenleriyle
verilebilir (verilmezse PATH'te aranir).
Calistirma (proje klasorunden, once 7_uygulama_olustur.py): python testler/hafta8_firefox_testi.py
"""
import argparse
import base64
import functools
import glob
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.parse

import cv2
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK); sys.path.insert(0, os.path.join(KOK, "testler"))
from ortak import CIKTI, mnist_formatina_getir, vuruslari_ciz  # noqa: E402
import hazir_testler as ht  # noqa: E402
from hafta7_testi import ORT_ADRES, sayi_ogeleri  # noqa: E402
from hafta8_testi import (HEDEF_JS, KONTRAST_JS, TASMA_JS, TOHUM, kalp, kayit_denetimi,  # noqa: E402
                          kod_gs_kaydet, yildiz)
from uygulama_testi import test_cizimleri, toplanan_cizimler  # noqa: E402

UYGULAMA_MODELI = "secilen_int8.onnx"


# ------------------------------------------------------------------------------------------ sunucu
def klasoru_hazirla(ort_klasoru):
    """Uygulama dosyalari gecici bir klasore kopyalanir. --ort-klasoru verilirse onnxruntime-web internetten degil
    bu klasordeki dosyalardan yuklenir (sayfadaki adres degistirilir, baska bir sey degismez)."""
    k = tempfile.mkdtemp(prefix="firefox_testi_")
    for ad in ("index.html", "sw.js", "manifest.webmanifest"):
        shutil.copy(os.path.join(KOK, ad), k)
    shutil.copytree(os.path.join(KOK, "simgeler"), os.path.join(k, "simgeler"))
    open(os.path.join(k, "cerceve.html"), "w", encoding="utf-8").write(
        '<!doctype html><meta charset="utf-8"><style>html, body { margin: 0 } iframe { border: 0; display: block }</style>'
        '<iframe id="f" name="f"></iframe><script>const q = new URLSearchParams(location.search), f = document.getElementById("f");'
        'f.style.width = q.get("g") + "px"; f.style.height = q.get("y") + "px"; f.src = q.get("s");</script>')
    if ort_klasoru:
        shutil.copytree(ort_klasoru, os.path.join(k, "ort"))
        for ad, eski, yeni in (("index.html", '"https://cdn.jsdelivr.net/npm/onnxruntime-web@" + ORT_SURUM + "/dist/"',
                                'new URL("ort/", location.href).href'),
                               ("sw.js", '"' + ORT_ADRES + '"', 'new URL("ort/", self.location.href).href')):
            m = open(os.path.join(k, ad), encoding="utf-8").read()
            assert m.count(eski) == 1, ad
            open(os.path.join(k, ad), "w", encoding="utf-8").write(m.replace(eski, yeni))
    return k


def sunucu(klasor):
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=klasor)
    h.extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm",
                        ".mjs": "text/javascript", ".webmanifest": "application/manifest+json"}
    h.log_message = lambda *a: None
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{s.server_address[1]}"


# ------------------------------------------------------------------------------------------ firefox
def firefox(indirme):
    from selenium import webdriver
    from selenium.webdriver.firefox.options import Options
    from selenium.webdriver.firefox.service import Service
    o = Options(); o.add_argument("-headless")
    if os.environ.get("FIREFOX"):
        o.binary_location = os.environ["FIREFOX"]
    for a, v in (("browser.download.folderList", 2), ("browser.download.dir", indirme), ("browser.download.useDownloadDir", True),
                 ("browser.download.always_ask_before_handling_new_types", False), ("browser.download.alwaysOpenPanel", False),
                 ("browser.helperApps.neverAsk.saveToDisk", "application/json,text/plain,application/octet-stream"),
                 ("intl.accept_languages", "tr-TR, tr")):
        o.set_preference(a, v)
    d = webdriver.Firefox(options=o, service=Service(os.environ.get("GECKODRIVER")) if os.environ.get("GECKODRIVER") else None)
    d.set_script_timeout(900)
    return d


def bekle_js(d, govde, *args):
    """govde: async fonksiyon govdesi (a[0], a[1]... arguman). Sonucu dondurur."""
    r = d.execute_async_script(
        "const cb = arguments[arguments.length - 1]; const a = Array.from(arguments).slice(0, -1);"
        "(async () => {" + govde + "})().then(cb, h => cb({__hata: String(h && h.stack || h)}));", *args)
    if isinstance(r, dict) and "__hata" in r:
        raise RuntimeError(r["__hata"])
    return r


def kosul(d, ifade, sure=20):
    t0 = time.time()
    while time.time() - t0 < sure:
        try:
            if d.execute_script("return !!(" + ifade + ");"):
                return
        except Exception:
            pass
        time.sleep(0.05)
    raise TimeoutError(ifade)


def pencere(d, gen, yuk):
    """ic genislik tam olarak gen olacak sekilde pencere boyutu"""
    d.set_window_size(gen, yuk)
    for _ in range(3):
        ic = d.execute_script("return [window.innerWidth, window.innerHeight]")
        if ic[0] == gen:
            break
        d.set_window_size(gen + (gen - ic[0]), yuk + (yuk - ic[1]))
    return d.execute_script("return [window.innerWidth, window.innerHeight]")


class Sayfa:
    """genislik 500 pikselden azsa sayfa cercevede acilir"""
    def __init__(self, d, adres):
        self.d, self.adres, self.cerceve = d, adres, False

    def ac(self, yol, gen, yuk):
        d = self.d; d.switch_to.default_content()
        if gen < 500:
            pencere(d, 1280, 1000)
            d.get(f"{self.adres}/cerceve.html?g={gen}&y={yuk}&s=" + urllib.parse.quote(yol, safe=""))
            kosul(d, "document.getElementById('f')"); d.switch_to.frame("f"); self.cerceve = True
        else:
            pencere(d, gen, yuk); d.get(self.adres + yol); self.cerceve = False
        kosul(d, "document.readyState === 'complete' && window.Uygulama")
        return d.execute_script("return [window.innerWidth, window.innerHeight]")

    def yenile(self):
        d = self.d
        if self.cerceve:
            d.switch_to.default_content(); d.refresh(); kosul(d, "document.getElementById('f')"); d.switch_to.frame("f")
        else:
            d.refresh()
        kosul(d, "document.readyState === 'complete' && window.Uygulama")

    def ekran(self, yol):
        from selenium.webdriver.common.by import By
        if self.cerceve:
            self.d.switch_to.default_content(); self.d.find_element(By.ID, "f").screenshot(yol); self.d.switch_to.frame("f")
        else:
            self.d.save_screenshot(yol)


class Katilimci:
    def __init__(self, d, dokunma):
        self.d, self.dokunma = d, dokunma

    def ciz(self, vuruslar, doluluk=0.6, genis=False):
        from selenium.webdriver.common.actions import interaction
        from selenium.webdriver.common.actions.action_builder import ActionBuilder
        from selenium.webdriver.common.actions.pointer_input import PointerInput
        from selenium.webdriver.common.by import By
        el = self.d.find_element(By.ID, "tuval")
        self.d.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
        W, H = self.d.execute_script("const r = arguments[0].getBoundingClientRect(); return [r.width, r.height]", el)
        p = np.array([q for v in vuruslar for q in v], float); x0, y0 = p.min(0)
        w, h = max(np.ptp(p[:, 0]), 1e-6), max(np.ptp(p[:, 1]), 1e-6)
        olc = min(W * (0.85 if genis else doluluk) / w, H * doluluk / h)
        ox, oy = -w * olc / 2, -h * olc / 2            # tuvalin ortasina gore
        tur = interaction.POINTER_TOUCH if self.dokunma else interaction.POINTER_MOUSE
        for v in vuruslar:
            ab = ActionBuilder(self.d, mouse=PointerInput(tur, "kalem"), duration=0)
            pa = ab.pointer_action
            adim = max(1, len(v) // 30)                 # en fazla ~30 nokta (fare olaylari tek tek gonderilir)
            noktalar = v[::adim] + ([v[-1]] if (len(v) - 1) % adim else [])
            pa.move_to(el, int(round(ox + (noktalar[0][0] - x0) * olc)), int(round(oy + (noktalar[0][1] - y0) * olc)))
            pa.pointer_down()
            for q in noktalar[1:]:
                pa.move_to(el, int(round(ox + (q[0] - x0) * olc)), int(round(oy + (q[1] - y0) * olc)))
            pa.pointer_up()
            ab.perform()
        time.sleep(0.15)

    def dokun(self, secici):
        from selenium.webdriver.common.by import By
        e = self.d.find_element(By.CSS_SELECTOR, secici)
        self.d.execute_script("arguments[0].scrollIntoView({block: 'center'})", e)
        e.click()


# ------------------------------------------------------------------------------------------ olcumler
SIRAYLA = "const s = []; for (const x of a[0]) s.push(await Uygulama.skorlar(x, a[1], a[2])); return s;"


def tek_rakam(d, motor):
    import onnxruntime as ort
    oturum = ort.InferenceSession(os.path.join(KOK, "onnx", UYGULAMA_MODELI), providers=["CPUExecutionProvider"])
    o = test_cizimleri(300)
    v = [[[list(q) for q in s] for s in x] for x, _ in o]; y = np.array([e for _, e in o])
    py28 = np.stack([mnist_formatina_getir(vuruslari_ciz(x)) for x in v])
    js28 = np.array(d.execute_script("return arguments[0].map(c => Uygulama.cizimden28(c))", v), np.uint8).reshape(-1, 28, 28)
    ref = oturum.run(None, {oturum.get_inputs()[0].name: py28.astype(np.float32)[:, None] / 255})[0]
    sonuc = {"dokunmatik_test_cizim": len(y), "python_dogruluk_%": round(100 * float((ref.argmax(1) == y).mean()), 2)}
    for m in (["ort", "js"] if motor == "ort" else ["js"]):
        # ayni 28x28 goruntude model: Firefox ile Python ayni skoru vermeli
        s = np.array(bekle_js(d, SIRAYLA, py28.reshape(len(y), -1).tolist(), m, UYGULAMA_MODELI), np.float32)
        # uctan uca: vuruslar Firefox'ta cizilip on islenir (tuval cizimi tarayicidan tarayiciya biraz farkli olabilir)
        u = np.array(bekle_js(d, SIRAYLA, js28.reshape(len(y), -1).tolist(), m, UYGULAMA_MODELI), np.float32).argmax(1)
        sonuc[m] = {"ayni_goruntude_python_ile_ayni_tahmin_%": round(100 * float((s.argmax(1) == ref.argmax(1)).mean()), 1),
                    "ayni_goruntude_en_buyuk_skor_farki": round(float(np.abs(s - ref).max()), 5),
                    "uctan_uca_python_ile_ayni_tahmin_%": round(100 * float((u == ref.argmax(1)).mean()), 1),
                    "uctan_uca_dogruluk_%": round(100 * float((u == y).mean()), 2)}
    t = toplanan_cizimler(os.path.join(KOK, "toplanan_veri"))
    if t:
        tv = [x for x, _, _ in t]; ty = np.array([e for _, e, _ in t])
        t28 = d.execute_script("return arguments[0].map(c => Uygulama.cizimden28(c))", tv)
        s = np.array(bekle_js(d, SIRAYLA, t28, motor, UYGULAMA_MODELI), np.float32).argmax(1)
        sonuc["toplanan_veri"] = {"cizim": len(ty), "dogru": int((s == ty).sum()), "dogruluk_%": round(100 * float((s == ty).mean()), 2)}
    return sonuc


def sayi_islem(d, motor):
    ogeler = sayi_ogeleri(ht.dokunmatik_kisiler(), ht.toplanan_kisiler(os.path.join(KOK, "toplanan_veri")))
    okunan = []
    for i in range(0, len(ogeler), 100):
        okunan += bekle_js(d, "const r = []; for (const v of a[0]) r.push((await Uygulama.sayiOku(v, a[1])).metin); return r;",
                           [o["vuruslar"] for o in ogeler[i:i + 100]], motor)
    sade = lambda m: str(m).replace(" ", "")
    return {"ornek": len(ogeler), "tam_dogru": sum(sade(x) == sade(o["metin"]) for x, o in zip(okunan, ogeler)),
            "okunan": okunan}


def fotograf(d, motor):
    from fotograf_okuma import FotografOkuyucu
    bilgi = json.load(open(os.path.join(KOK, "onnx", "bilgi.json"), encoding="utf-8"))
    okuyucu = FotografOkuyucu(os.path.join(KOK, "onnx", UYGULAMA_MODELI), bilgi[UYGULAMA_MODELI].get("rakam_degil"))
    ayni = dogru = 0; fotolar = ht.hazir_fotograflar(40, tohum=TOHUM)
    for jpg, metin, _ in fotolar:
        bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR); rgb = np.ascontiguousarray(bgr[..., ::-1])
        py = okuyucu.gri_oku(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), rgb)
        js = bekle_js(d, """const b = atob(a[0]), rgb = new Uint8Array(b.length);
            for (let i = 0; i < b.length; i++) rgb[i] = b.charCodeAt(i);
            const W = a[1], H = a[2], rgba = new Uint8Array(W * H * 4);
            for (let i = 0; i < W * H; i++) { rgba[4*i] = rgb[3*i]; rgba[4*i+1] = rgb[3*i+1]; rgba[4*i+2] = rgb[3*i+2]; rgba[4*i+3] = 255; }
            const s = await Uygulama.fotografGri(FotografOkuma.griyeCevir(rgba, W * H), W, H, a[3], rgb);
            return { metin: s.metin, kutular: s.satirlar.map(x => x.rakamlar.map(r => r.kutu)) };""",
                      base64.b64encode(rgb.tobytes()).decode(), bgr.shape[1], bgr.shape[0], motor)
        ayni += js["metin"] == py["metin"] and js["kutular"] == [[r["kutu"] for r in x["rakamlar"]] for x in py["satirlar"]]
        dogru += js["metin"].replace(" ", "") == metin
    return {"fotograf": len(fotolar), "python_ile_ayni": int(ayni), "tam_dogru": int(dogru)}


def rakam_degil(d):
    import importlib
    h9 = importlib.import_module("hafta9_testi")
    sonuc = {}
    for ad, x in h9.ornekler([]).items():
        py = h9.python_karari(x)
        for m in ("ort", "js"):
            js = np.array(bekle_js(d, "const r = []; for (const g of a[0]) r.push(await Uygulama.retKarari(g, a[1])); return r;",
                                   x.reshape(len(x), -1).tolist(), m))
            sonuc.setdefault(ad, {"ornek": int(len(x)), "python_ret_%": round(100 * float(py.mean()), 1)})
            sonuc[ad][f"{m}_ayni_karar_%"] = round(100 * float((js == py).mean()), 2)
    return sonuc


def akis(d, adres, indirme, gen, yuk, dokunma, rakamlar, foto, ekran_klasoru, ad):
    """Bir katilimcinin testi bastan sona yapmasi (sonuc dosya olarak indirilir)."""
    sf = Sayfa(d, adres)
    sf.ac("/index.html", gen, yuk); d.execute_script("localStorage.clear()")
    ic = sf.ac("/index.html?test", gen, yuk); kosul(d, "document.getElementById('testOnay')")
    k = Katilimci(d, dokunma); sonuc = {"pencere": ic, "giris": "dokunma" if dokunma else "fare"}
    sf.ekran(os.path.join(ekran_klasoru, f"firefox_{ad}_1_onay.png"))
    sonuc["onaysiz_baslanamiyor"] = d.execute_script("return document.getElementById('testBasla').disabled")
    k.dokun("#oncekiSecim label:nth-child(1)"); k.dokun("label.onay"); k.dokun("#testBasla")
    kosul(d, "!document.getElementById('testSerit').hidden")
    rng = np.random.default_rng(TOHUM)
    gorevler = d.execute_script("return Uygulama.test.durum().adimlar")
    for i, g in enumerate(gorevler):
        if i == 7:                                   # test ortasinda sayfa yeniden yuklenir
            sf.yenile(); kosul(d, "document.getElementById('testSerit') && !document.getElementById('testSerit').hidden")
            sonuc["yeniden_yuklenince_sira"] = d.execute_script("return Uygulama.test.durum().sira")
        mod = d.execute_script("return document.body.className")
        if g["tur"] == "rakam":
            kisi = rakamlar[int(g["hedef"])]
            k.ciz(kisi[int(rng.integers(len(kisi)))])
            if i == 0:
                sf.ekran(os.path.join(ekran_klasoru, f"firefox_{ad}_2_rakam.png"))
            if i == 1:
                k.dokun("#duzeltAc"); k.dokun(f"#duzeltRakamlar button[data-rakam='{g['hedef']}']")
        elif g["tur"] in ("sayi", "islem"):
            if mod != "sayi-modu":
                k.dokun("#modSayi")
            k.ciz(ht.sayi_ornegi(g["hedef"].replace(" ", ""), {r: rakamlar[r] for r in range(10)}, rng), doluluk=0.55, genis=True)
            if g["tur"] == "islem" and "+" in g["hedef"]:
                sf.ekran(os.path.join(ekran_klasoru, f"firefox_{ad}_3_islem.png"))
        elif g["tur"] == "rakamdegil":
            if mod == "sayi-modu":
                k.dokun("#modRakam")
            k.ciz(yildiz() if i % 2 else kalp())
        elif g["tur"] == "acikla":
            k.ciz(rakamlar[7][0]); k.dokun("#acikla"); time.sleep(0.2)
        else:
            from selenium.webdriver.common.by import By
            yol = os.path.join(indirme, "foto.jpg"); open(yol, "wb").write(foto[0])
            d.find_element(By.ID, "fotoSec").send_keys(yol); os.remove(yol)
            kosul(d, "!document.getElementById('testYazilan').hidden", 30)
            e = d.find_element(By.ID, "testYazilan"); e.clear(); e.send_keys(foto[1].replace("\n", ""))
        kosul(d, "!document.getElementById('testSonraki').disabled")
        k.dokun("#testSonraki")
        kosul(d, f"Uygulama.test.durum().sira === {i + 1}")
    kosul(d, "document.querySelector('.olcek')")
    sf.ekran(os.path.join(ekran_klasoru, f"firefox_{ad}_4_anket.png"))
    sonuc["eksik_anketle_gonderilemiyor"] = d.execute_script("return document.getElementById('testGonder').disabled")
    for m, c in enumerate([4, 2, 5, 1, 4, 2, 5, 1, 4, 2]):      # beklenen SUS puani 85
        k.dokun(f".olcek[data-madde='{m}'] label:nth-child({c})")
    from selenium.webdriver.common.by import By
    d.find_element(By.ID, "testYorum").send_keys("Deneme yorumu")
    onceki = set(os.listdir(indirme))
    k.dokun("#testGonder"); kosul(d, "document.getElementById('testIndir')", 60)
    sonuc["kimliksiz_ekran"] = d.execute_script("return document.getElementById('testBaslik').textContent")
    k.dokun("#testIndir")
    t0 = time.time(); yeni = []
    while time.time() - t0 < 20 and not yeni:
        yeni = [f for f in set(os.listdir(indirme)) - onceki if f.endswith(".json")]; time.sleep(0.2)
    if not yeni:
        sonuc["indirilen_dosya"] = None; return sonuc
    time.sleep(0.5)
    metin = open(os.path.join(indirme, yeni[0]), encoding="utf-8").read()
    sonuc["indirilen_dosya"] = yeni[0]
    sonuc["kod_gs_kabul"] = kod_gs_kaydet(metin)["durum"] == "tamam"
    sonuc["kayit"] = kayit_denetimi(json.loads(metin), foto[1])
    return sonuc


def erisilebilirlik(d, adres):
    sonuc, sf = {}, Sayfa(d, adres)
    for gen, yuk in [(360, 740), (412, 915), (768, 1024), (1280, 900)]:
        olcum = {}
        for durum in ("rakam", "sayi", "test_onay", "test_gorev", "test_anket"):
            sf.ac("/index.html", gen, yuk); d.execute_script("localStorage.clear()")
            ic = sf.ac("/index.html?test" if durum.startswith("test") else "/index.html", gen, yuk); time.sleep(0.4)
            if durum == "sayi":
                d.execute_script("document.getElementById('modSayi').click()")
            if durum in ("test_gorev", "test_anket"):
                kosul(d, "document.getElementById('testOnay')")
                d.execute_script("document.querySelector('#oncekiSecim label:nth-child(1)').click(); document.querySelector('label.onay').click();"
                                 "document.getElementById('testBasla').click()")
                kosul(d, "!document.getElementById('testSerit').hidden")
            if durum == "test_anket":                    # gorevler bitmis gibi: anket ekrani
                d.execute_script("""const x = JSON.parse(localStorage.getItem('rakam-tanima-kullanici-testi'));
                                    x.sira = x.adimlar.length; x.bitti = true;
                                    localStorage.setItem('rakam-tanima-kullanici-testi', JSON.stringify(x));""")
                sf.yenile(); kosul(d, "document.querySelector('.olcek')")
            for ac in ("#ayrinti", "#hakkinda"):
                d.execute_script(f"const e = document.querySelector('{ac}'); if (e) e.open = true")
            time.sleep(0.2)
            t = d.execute_script("return (" + TASMA_JS + ")()")
            h = d.execute_script("return (" + HEDEF_JS + ")()")
            k = d.execute_script("return (" + KONTRAST_JS + ")()")
            if gen == 360 and durum in ("rakam", "test_gorev"):
                sf.ekran(os.path.join(CIKTI, "hafta8_ekran", f"firefox_genislik360_{durum}.png"))
            olcum[durum] = {"pencere": ic, "yatay_kaydirma": t["sayfa"] > t["pencere"], "dugme_sayisi": len(h),
                            "kucuk_dugmeler": [x for x in h if x["genislik"] < 44 or x["yukseklik"] < 44],
                            "metin_sayisi": len(k), "dusuk_kontrast": [x for x in k if x["oran"] < x["gereken"]]}
        olcum["dil"] = d.execute_script("return document.documentElement.lang")
        sonuc[str(gen)] = olcum
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ort-klasoru", default=None, help="onnxruntime-web dosyalari icin yerel klasor (istege bagli)")
    args = ap.parse_args()
    os.chdir(KOK)
    adres = sunucu(klasoru_hazirla(args.ort_klasoru))
    indirme = tempfile.mkdtemp(prefix="firefox_indirme_")
    ekran_klasoru = os.path.join(CIKTI, "hafta8_ekran"); os.makedirs(ekran_klasoru, exist_ok=True)
    toplanan = ht.toplanan_kisiler(os.path.join(KOK, "toplanan_veri"))
    rakamlar = toplanan[sorted(toplanan)[3]]
    foto = ht.hazir_fotograflar(1, tohum=TOHUM)[0][:2]
    d = firefox(indirme)
    try:
        sonuc = {"tarayici": d.capabilities.get("browserName") + " " + d.capabilities.get("browserVersion"),
                 "isletim_sistemi": d.capabilities.get("platformName")}
        pencere(d, 1280, 900)
        d.get(adres + "/index.html")
        motor = bekle_js(d, "return await Uygulama.hazir;")
        sonuc["acilis"] = {"hesaplayan": motor, "onnxruntime_web": d.execute_script("return Uygulama.ortDurum()"),
                           "kullanici_araci": d.execute_script("return navigator.userAgent")}
        print(json.dumps(sonuc, ensure_ascii=False), flush=True)
        sonuc["tek_rakam"] = tek_rakam(d, motor); print("tek rakam", sonuc["tek_rakam"], flush=True)
        sonuc["sayi_islem"] = sayi_islem(d, motor); print("sayi ve islem", sonuc["sayi_islem"]["tam_dogru"], flush=True)
        sonuc["fotograf"] = fotograf(d, motor); print("fotograf", sonuc["fotograf"], flush=True)
        sonuc["rakam_degil"] = rakam_degil(d); print("rakam degil", sonuc["rakam_degil"], flush=True)
        for ad, gen, yuk, dokunma in (("bilgisayar", 1280, 900, False), ("telefon_boyutu", 412, 900, True)):
            t0 = time.perf_counter()
            try:
                x = akis(d, adres, indirme, gen, yuk, dokunma, rakamlar, foto, ekran_klasoru, ad)
            except Exception as h:
                if not dokunma:
                    raise
                print("dokunma ile olmadi, fareyle deneniyor:", str(h)[:200])    # geckodriver dokunmayi desteklemezse
                x = akis(d, adres, indirme, gen, yuk, False, rakamlar, foto, ekran_klasoru, ad)
            x["sure_sn"] = round(time.perf_counter() - t0, 1)
            sonuc["akis_" + ad] = x
            print(ad, json.dumps({a: b for a, b in x.items() if a != "kayit"}, ensure_ascii=False), flush=True)
            print(json.dumps(x.get("kayit"), ensure_ascii=False)[:1200], flush=True)
        sonuc["erisilebilirlik"] = erisilebilirlik(d, adres)
        for gen, o in sonuc["erisilebilirlik"].items():
            for durum, x in o.items():
                if isinstance(x, dict):
                    print(gen, durum, x["pencere"], "kaydirma:", x["yatay_kaydirma"], "kucuk:", [(y["oge"], y["genislik"], y["yukseklik"]) for y in x["kucuk_dugmeler"]],
                          "dusuk:", [(y["metin"], y["oran"]) for y in x["dusuk_kontrast"]])
    finally:
        d.quit()
    with open(os.path.join(CIKTI, "hafta8_firefox_testi.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
