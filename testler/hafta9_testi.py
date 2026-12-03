"""
9. hafta: son duzeltmelerin uygulamadaki denetimi (Chromium)

1) "Rakam degil" karari (H5, IG-07): uygulamadaki karar (MSP + rakam dedektoru) Python'daki kararla ayni mi?
   onnxruntime-web ve yedek hesaplayici ayri ayri denenir. Ornekler: dokunmatik test kumesinden 600 cizim, toplanan
   verinin 1.000 cizimi, 6. haftadaki rakam olmayan ornekler (300 EMNIST harfi, 300 Quick, Draw! cizimi) ve verilirse
   kullanici testindeki gercek cizimler.
2) "Neden?" dugmesi (H6): 8. haftada "Acikla" dugmesini adi verilmeden 13 katilimcidan 5'i buldu. Dugme tahminin
   hemen altina tasindi, basligi "Neden 7?" gibi tahmin edilen rakami soyler. Telefon (360 ve 412 piksel) ve bilgisayar
   boyutunda bir rakam cizildikten sonra: dugme kaydirmadan gorunuyor mu, tahminin altinda mi, en az 44x44 mu,
   basliginda rakam var mi, basinca isi haritasi aciliyor ve tuval gorunuyor mu?
3) Tahmin suresi (H3, IG-04): rakam modeli + dedektor, 100 tekrarin medyani; islemci 1 ve 4 kat yavaslatilarak.

Calistirma (proje klasorunden, once 7_uygulama_olustur.py):
    python testler/hafta9_testi.py [Drive'dan indirilen kullanici testi zip'i]
"""
import argparse
import importlib
import json
import os
import sys
import tempfile

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK); sys.path.insert(0, os.path.join(KOK, "testler"))
from ortak import CIKTI  # noqa: E402
import hazir_testler as ht  # noqa: E402
from hafta7_testi import ORT_ADRES, bos_port, sunucuyu_baslat  # noqa: E402
from hafta8_testi import Katilimci  # noqa: E402

UYGULAMA_MODELI = "secilen_int8.onnx"
YEREL_ORT = None                     # --ort-klasoru verilirse onnxruntime-web bu klasorden yuklenir
KARAR = "async ([xs, m]) => { const r = []; for (const x of xs) r.push(await Uygulama.retKarari(x, m)); return r; }"


def ornekler(kayitlar):
    d = np.load(os.path.join(KOK, "veri", "dokunmatik.npz"))
    rng = np.random.default_rng(9)
    k = {"Dokunmatik test (600)": d["x"][rng.choice(len(d["x"]), 600, replace=False)]}
    if os.path.exists(os.path.join(KOK, "veri", "toplanan.npz")):
        k["Toplanan veri (1.000)"] = np.load(os.path.join(KOK, "veri", "toplanan.npz"), allow_pickle=True)["x"]
    o = np.load(os.path.join(CIKTI, "hafta6_ornek_rakam_degil.npz"))["x"]
    k["EMNIST harfleri (300)"], k["Quick, Draw! (300)"] = o[:300], o[300:600]
    if kayitlar:
        kt = importlib.import_module("12_kullanici_testi")
        r, dd = [], []
        for kay in kt.kayitlari_oku(kayitlar):
            r += [np.array(x["goruntu"], np.uint8).reshape(28, 28) for x in kay["ornekler"]]
            dd += [np.array(x["goruntu"], np.uint8).reshape(28, 28) for x in kay["rakam_degil"]]
        k["Kullanıcı testi rakamları"], k["Kullanıcı testi rakam olmayanları"] = np.stack(r), np.stack(dd)
    return k


def python_karari(x):
    from fotograf_okuma import FotografOkuyucu
    bilgi = json.load(open(os.path.join(KOK, "onnx", "bilgi.json"), encoding="utf-8"))
    ok = FotografOkuyucu(os.path.join(KOK, "onnx", UYGULAMA_MODELI), bilgi[UYGULAMA_MODELI].get("rakam_degil"))
    z = ok.skorlar(x); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return ok.ret_karari(x, p.max(1))


def karar_denetimi(sayfa, motor, kume):
    sonuc = {}
    for ad, x in kume.items():
        py = python_karari(x)
        for m in (["ort", "js"] if motor == "ort" else ["js"]):
            js = np.array(sayfa.evaluate(KARAR, [x.reshape(len(x), -1).tolist(), m]))
            sonuc.setdefault(ad, {"ornek": int(len(x)), "python_ret_%": round(100 * float(py.mean()), 1)})
            sonuc[ad][f"{m}_ayni_karar_%"] = round(100 * float((js == py).mean()), 2)
    return sonuc


def neden_denetimi(tarayici, adres, rakamlar, ekran_klasoru):
    sonuc = {}
    for ad, vp, dokunma in (("telefon_360", {"width": 360, "height": 740}, True), ("telefon_412", {"width": 412, "height": 915}, True),
                            ("bilgisayar_1280", {"width": 1280, "height": 800}, False)):
        b = tarayici.new_context(viewport=vp, device_scale_factor=2 if dokunma else 1, has_touch=dokunma, is_mobile=dokunma, locale="tr-TR")
        if YEREL_ORT:
            b.route(ORT_ADRES + "**", YEREL_ORT)
        s = b.new_page(); s.goto(adres); s.evaluate("Uygulama.hazir")
        k = Katilimci(s, dokunma); k.ciz(rakamlar[7][0]); s.wait_for_timeout(300)
        o = s.evaluate("""() => {
            const d = document.getElementById("acikla").getBoundingClientRect(), r = document.getElementById("rakam").getBoundingClientRect();
            const kart = document.querySelector(".sonuc").getBoundingClientRect();
            return { dugme: [d.x, d.y, d.width, d.height], rakam_alt: r.bottom, kart: [kart.top, kart.bottom], pencere: innerHeight,
                     baslik: document.getElementById("nedenBaslik").textContent, tahmin: document.getElementById("rakam").textContent,
                     kaydirma: scrollY, etkin: !document.getElementById("acikla").disabled }; }""")
        x = {"baslik": o["baslik"], "tahmin": o["tahmin"],
             "kaydirmadan_gorunuyor": o["dugme"][1] >= 0 and o["dugme"][1] + o["dugme"][3] <= o["pencere"] and o["kaydirma"] == 0,
             "tahminin_altinda": o["kart"][0] <= o["dugme"][1] <= o["kart"][1] and o["dugme"][1] >= o["rakam_alt"] - 1,
             "boyut": [round(o["dugme"][2]), round(o["dugme"][3])], "en_az_44": o["dugme"][2] >= 44 and o["dugme"][3] >= 44,
             "baslikta_rakam_var": o["tahmin"] in o["baslik"], "etkin": o["etkin"]}
        s.screenshot(path=os.path.join(ekran_klasoru, f"neden_{ad}_1.png"))
        k.dokun("#acikla"); s.wait_for_timeout(400)
        o2 = s.evaluate("""() => { const t = document.getElementById("tuval").getBoundingClientRect(), i = document.getElementById("isi");
            const c = i.getContext("2d").getImageData(0, 0, i.width, i.height).data; let n = 0; for (let j = 3; j < c.length; j += 4) if (c[j] > 0) n++;
            return { basili: document.getElementById("acikla").getAttribute("aria-pressed"), tuval: [t.top, t.bottom], pencere: innerHeight,
                     isi_piksel: n, aciklama: getComputedStyle(document.getElementById("isiAciklama")).display }; }""")
        x.update({"basinca_isi_haritasi": o2["basili"] == "true" and o2["isi_piksel"] > 0 and o2["aciklama"] != "none",
                  "basinca_tuvalin_ustu_gorunuyor": o2["tuval"][0] >= 0 and o2["tuval"][0] < o2["pencere"]})
        s.screenshot(path=os.path.join(ekran_klasoru, f"neden_{ad}_2.png"))
        sonuc[ad] = x
        b.close()
    return sonuc


def sure_denetimi(sayfa, motor):
    sonuc = {}
    cdp = sayfa.context.new_cdp_session(sayfa)
    bilgi = json.load(open(os.path.join(KOK, "onnx", "bilgi.json"), encoding="utf-8"))
    dedektor = bilgi[UYGULAMA_MODELI]["rakam_degil"].get("dedektor")
    for oran in (1, 4):
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": oran})
        r = sayfa.evaluate("""async ([m, ad, ded]) => {
            const g = new Array(784).fill(0);
            for (let i = 4; i < 24; i++) { g[i * 28 + 14] = 255; g[i * 28 + 13] = 200; }        // dikey cizgi (1 rakami)
            const olc = async (f) => { for (let i = 0; i < 10; i++) await f(); const t = [];
              for (let i = 0; i < 100; i++) { const t0 = performance.now(); await f(); t.push(performance.now() - t0); }
              t.sort((a, b) => a - b); return (t[49] + t[50]) / 2; };
            const r = { model: await olc(() => Uygulama.skorlar(g, m, ad)) };
            if (ded) { r.dedektor = await olc(() => Uygulama.skorlar(g, m, ded));
                       r.model_ve_karar = await olc(() => Uygulama.retKarari(g, m, ad)); }      // model + dedektor
            return r; }""", [motor, UYGULAMA_MODELI, dedektor])
        sonuc[f"islemci_{oran}x"] = {k: round(v, 3) for k, v in r.items()}
    cdp.send("Emulation.setCPUThrottlingRate", {"rate": 1})
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kayitlar", nargs="*", help="kullanici testi kayitlari (istege bagli)")
    ap.add_argument("--ort-klasoru", default=None)
    a = ap.parse_args()
    kayitlar = [os.path.abspath(y) for y in a.kayitlar]
    os.chdir(KOK)
    from playwright.sync_api import sync_playwright
    from uygulama_testi import yerel_ort
    kume = ornekler(kayitlar)
    toplanan = ht.toplanan_kisiler(os.path.join(KOK, "toplanan_veri")); rakamlar = toplanan[sorted(toplanan)[3]]
    ekran = os.path.join(CIKTI, "hafta9_ekran"); os.makedirs(ekran, exist_ok=True)
    port = bos_port(); sunucuyu_baslat(port, tempfile.mkdtemp(prefix="geri_bildirim_")); adres = f"http://127.0.0.1:{port}/"
    with sync_playwright() as p:
        t = p.chromium.launch(executable_path=os.environ.get("CHROMIUM") or None)
        global YEREL_ORT
        YEREL_ORT = yerel_ort(a.ort_klasoru) if a.ort_klasoru else None
        b = t.new_context()
        if YEREL_ORT:
            b.route(ORT_ADRES + "**", YEREL_ORT)
        s = b.new_page(); hatalar = []; s.on("pageerror", lambda e: hatalar.append(str(e)))
        s.goto(adres); motor = s.evaluate("Uygulama.hazir")
        sonuc = {"motor": motor, "rakam_degil_karari": karar_denetimi(s, motor, kume)}
        print(json.dumps(sonuc, ensure_ascii=False, indent=1), flush=True)
        sonuc["sure_ms_medyan"] = sure_denetimi(s, motor); print(sonuc["sure_ms_medyan"], flush=True)
        sonuc["neden_dugmesi"] = neden_denetimi(t, adres, rakamlar, ekran)
        print(json.dumps(sonuc["neden_dugmesi"], ensure_ascii=False, indent=1), flush=True)
        sonuc["sayfa_hatalari"] = hatalar
        t.close()
    with open(os.path.join(CIKTI, "hafta9_testi.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
