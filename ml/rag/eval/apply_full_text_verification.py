"""
apply_full_text_verification.py  (Priority 2: source verification, 2026-11-16)
------------------------------------------------------------------------------
Records, in backend/kb_sources.json, the result of reading the FULL text of the authoritative pages (fetched by sub-agents that returned verbatim quotes; page text, not search summaries).
The knowledge-base text itself is NOT edited here: where a read source disagrees with the KB, or does not cover a KB claim, that is recorded as a note and surfaced in the analysis response
(`reference_sources.source_notes`). Nothing is added to the KB without a source that was actually read.

Per URL status
  FULL      page text read in full (a page truncated by the fetch tool is marked PARTIAL)
  SUMMARY   the fetch tool returned only a model summary (site navigation filled the page): NOT verified
  FAILED    could not be read (reason recorded); nothing from it is used
    python -m ml.rag.eval.apply_full_text_verification
"""
import json

from ml.common.plantvillage_data import PROJECT_ROOT

P = PROJECT_ROOT / "backend" / "kb_sources.json"
DATE = "2026-11-16"
FULL = {
    "https://www.vegetables.cornell.edu/crops/tomatoes/late-blight/", "https://extension.psu.edu/tomato-potato-late-blight-in-the-home-garden", "https://vegpath.plantpath.wisc.edu/diseases/tomato-septoria-leaf-spot/",
    "https://www.vegetables.cornell.edu/pest-management/disease-factsheets/tomato-leaf-mold/", "https://extension.psu.edu/managing-leaf-mold-in-high-tunnels", "https://ipm.ucanr.edu/agriculture/tomato/bacterial-spot/",
    "https://www.extension.purdue.edu/extmedia/BP/BP-35.html", "https://ipm.ucanr.edu/agriculture/grape/esca-black-measles/", "https://cals.cornell.edu/news/2014/03/grapes-101-managing-black-rot",
    "https://ipm.ucanr.edu/agriculture/citrus/huanglongbing/", "https://www.extension.purdue.edu/extmedia/BP/BP-56.html", "https://cropprotectionnetwork.org/encyclopedia/gray-leaf-spot-of-corn",
    "https://cals.cornell.edu/field-crops/corn/diseases-of-corn/northern-corn-leaf-blight", "https://cals.cornell.edu/field-crops/corn/diseases-of-corn/common-rust", "https://ipm.ucanr.edu/agriculture/peppers/bacterial-spot/",
    "https://site.extension.uga.edu/peaches/2025/09/an-update-of-bacterial-spot-in-peaches/", "https://ipm.ucanr.edu/PMG/GARDEN/FRUIT/DISEASE/leafscorch.html", "https://content.ces.ncsu.edu/leaf-scorch-of-strawberry",
    "https://vegpath.plantpath.wisc.edu/diseases/potato-early-blight/", "https://content.ces.ncsu.edu/north-carolina-winegrape-growers-guide/chapter-8-pest-management"}
FULL |= {"https://ipm.cahnr.uconn.edu/tomato-spider-mites/", "https://agsci.colostate.edu/agbio/ipm-pests/spider-mite/", "https://extension.usu.edu/planthealth/research/cherry-powdery-mildew-in-utah",
         "https://hortsense.cahnrs.wsu.edu/fact-sheet/tomato-mosaic-viruses/", "https://ipm.ucanr.edu/agriculture/tomato/tomato-yellow-leaf-curl/",
         "https://apps.lucidcentral.org/pppw_v12/text/web_full/entities/tomato_target_spot_163.htm"}
PARTIAL = {"https://www.vegetables.cornell.edu/pest-management/disease-factsheets/cucurbit-powdery-mildew/": "tool truncated the page at 39,897 of 51,363 characters; quotes taken from the verbatim part only"}
SUMMARY = {"https://extension.psu.edu/pome-fruit-disease-rust", "https://extension.psu.edu/grape-disease-black-rot", "https://extension.psu.edu/tobacco-mosaic-virus-tmv"}
FAILED = {  # url -> reason
    "https://www.umass.edu/agriculture-food-environment/vegetable/fact-sheets/solanaceous-early-blight": "HTTP 403", "https://extension.okstate.edu/programs/digital-diagnostics/plant-diseases/early-blight-of-tomato.html": "HTTP 403",
    "https://plantpathology.mgcafe.uky.edu/sites/plantpathology.ca.uky.edu/files/PPFS-VG-25.pdf": "connection refused",
    "https://extension.umn.edu/disease-management/early-blight-tomato-and-potato": "HTTP 403", "https://extension.umd.edu/resource/early-blight-tomatoes": "certificate rejected",
    "https://extension.umd.edu/resource/late-blight-tomato-and-potato": "certificate rejected", "https://extension.umd.edu/resource/septoria-leaf-spot-tomatoes": "certificate rejected",
    "https://extension.umn.edu/disease-management/tomato-leaf-mold": "HTTP 403", "https://extension.umn.edu/disease-management/bacterial-spot-tomato-and-pepper": "HTTP 403",
    "https://edis.ifas.ufl.edu/publication/pp353": "redirect loop", "https://edis.ifas.ufl.edu/pp351": "redirect loop", "https://extension.umn.edu/diseases/tomato-mosaic-virus-and-tobacco-mosaic-virus": "HTTP 403",
    "https://ipm.ucanr.edu/legacy_assets/pdf/pmg/tombrochure04notrifold.pdf": "PDF returned as unreadable binary", "https://extension.umn.edu/plant-diseases/cedar-apple-rust": "HTTP 403",
    "https://grapes.extension.org/grapevine-measles/": "DNS failure", "https://grapes.extension.org/black-rot-of-grapes/": "DNS failure", "https://extension.umn.edu/corn-pest-management/northern-corn-leaf-blight": "HTTP 403"}
NOTES = {   # label -> notes (KB claim vs what the pages that WERE read say)
    "Potato___Early_blight": "DISAGREES: KB rotation 'at least two years'; the Wisconsin page says 3-4 years. KB temperature range (75-85 F) and 'alternating wet and dry periods' are not on the page (it names high humidity, prolonged leaf wetness, poor airflow, nitrogen deficiency).",
    "Corn_(maize)___Common_rust_": "DISAGREES (numeric): KB favours 60-77 F; the Cornell page says 60-70 F. KB fungicide statement is not covered by the page (it names resistant hybrids as the primary strategy and notes late infections have limited yield impact).",
    "Peach___Bacterial_spot": "DISAGREES in emphasis: KB says preventive copper sprays 'can reduce severity'; the UGA 2025 commentary states 'Spray management is ineffective, and the disease has become more endemic'. Overwintering in twig cankers is not covered by that page. Single short commentary: treat as a caution, not a refutation.",
    "Pepper,_bell___Bacterial_spot": "NUANCE: KB says copper 'applied preventively'; the UC pepper page says copper is justified only under high disease pressure and that copper resistance occurs in California. 'Copper + mancozeb' comes from the UC TOMATO page, not the pepper page.",
    "Tomato___Septoria_leaf_spot": "PARTIAL: the Wisconsin page names copper and chlorothalonil; mancozeb (in the KB) is not named there. Rotation 1-2 years, staking, mulching, debris removal agree.",
    "Apple___Cedar_apple_rust": "PARTIAL: Purdue agrees on the two-host life cycle, juniper overwintering, no apple-to-apple spread, gall removal, resistant cultivars. The KB fungicide names (myclobutanil, propiconazole), 'pink bud' timing and the 2-3 week bloom window are NOT verifiable from pages read (Penn State returned only a summary, UMN 403).",
    "Grape___Esca_(Black_Measles)": "PARTIAL: UC agrees on the fungal complex, pruning-wound infection and 'cannot be eradicated by fungicide'. KB statements that symptoms worsen in hot dry periods and that wound sealants protect wounds are not on the UC page (it refers to the Eutypa page, not read).",
    "Grape___Black_rot": "AGREES (Cornell): causal fungus, overwintering in mummies and cane lesions, pre-bloom to two weeks after bloom as the critical window, sanitation. 'Tendrils' and the anamorph name in the KB are not verified.",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "PARTIAL (NCSU, newly added source): causal fungus Pseudocercospora vitis, late-season occurrence, controlled by a standard spray program, air-circulation practices. Overwintering in fallen leaves and the leaf-wetness requirement in the KB are NOT covered by the page; a second page (Kentucky) could not be fetched.",
    "Orange___Haunglongbing_(Citrus_greening)": "AGREES on cause, psyllid and graft transmission, no cure, vector control and tree removal. NOT in the KB: the UC page lists oxytetracycline / streptomycin use (California). KB statements on weather are not covered by the page.",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "AGREES (Purdue): residue survival, wind and rain splash, humidity/wetness/temperature, rotation, tillage, resistant hybrids. KB 'avoid excessive plant density' and the tasseling/silking spray timing are not on the pages read.",
    "Corn_(maize)___Northern_Leaf_Blight": "PARTIAL (Cornell only; UMN 403): cause, wind-borne spread, resistant hybrids agree. KB 65-80 F and residue overwintering are not covered by the page ('wet humid cool weather').",
    "Tomato___Leaf_Mold": "AGREES: >85 % humidity, spread by air/handling, residue survival. KB 'does not require leaf wetness as strongly' is not covered by the pages read.",
    "Tomato___Late_blight": "AGREES (Cornell, Penn State): cool moist conditions, wind spread, tuber / cull-pile survival, preventive fungicide; no variety has complete resistance.",
    "Tomato___Bacterial_spot": "AGREES (UC): seed-borne, splash spread, copper is partial and protectant only, no cure. KB 'several Xanthomonas species' vs page 'X. campestris pv. vesicatoria' (older nomenclature).",
    "Squash___Powdery_mildew": "AGREES (Cornell, page read PARTIAL): Podosphaera xanthii / Erysiphe cichoracearum, infection without free water (rain unfavourable), wind spread, sulfur / oil / resistant varieties. KB 'cool nights' and 'removing infected leaves slows spread' are not covered.",
    "Strawberry___Leaf_scorch": "AGREES (UC, NCSU): Diplocarpon earlianum, wet warm weather, splash spread, overwinters in debris, drip irrigation, renovation. KB 'rotate to a new site every few years' is not on the pages (UC suggests growing as an annual).",
    "Potato___Late_blight": "AGREES (Penn State): Phytophthora infestans, 65-70 F and near-100 % humidity, wind spread, tuber survival, cull-pile destruction. 'Early vine killing' in the KB is not covered.",
    "Tomato___Early_blight": "NOT READ: UMN 403, UMD certificate error, and (second round) UMass and Oklahoma State 403. Remains at search-summary level.",
    "Tomato___Target_Spot": "DISAGREES on rotation (one page only; a Pacific Islands extension sheet, less authoritative than the others): KB says rotate out of tomato for 1-2 years, the page says 3 years. Agrees on warm wet conditions, wind-blown rain spread, chlorothalonil (the page also names copper oxychloride and mancozeb), no overhead irrigation, removing infected lower leaves. EDIS (UF) and Kentucky pages could not be read.",
    "Tomato___Tomato_mosaic_virus": "PARTIAL (WSU HortSense only): spread by tools, hands and clothing, no chemical control, remove and destroy infected plants, resistant varieties, wash hands and avoid tobacco agree. Survival in dried debris / on tobacco products, 'not weather-dependent' and 'avoid working with wet plants' in the KB are NOT covered by the page. UMN 403, UMass 403, Kentucky unreachable.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "PARTIAL (UC IPM only): whitefly (Bemisia) vector, resistant varieties, fine-mesh row covers, rogue diseased plants, weed management agree. OMISSION in the KB: UC says long-distance spread is mainly through the movement of infected transplants, while the KB says it spreads 'entirely by whitefly feeding' and that it 'cannot spread without the whitefly'. KB 'reflective mulches' and 'Ty-gene' are not on the page (the page covers no chemical control).",
    "Tomato___Spider_mites Two-spotted_spider_mite": "AGREES (UConn, Colorado State; new sources): Tetranychus urticae, hot dry conditions and drought stress, stippling / webbing, soaps / oils / miticides with resistance rotation, natural enemies, spread by crawling and silk (ballooning). Not covered: 'dusty environments' and spread on clothing / tools. Predatory mites: Colorado State says releases are not effective outdoors (KB says especially in greenhouses: consistent).",
    "Cherry_(including_sour)___Powdery_mildew": "DISAGREES (Utah State only; new source): the KB says the fungus overwinters 'in infected buds'; the page says it overwinters as chasmothecia (fruiting bodies). The KB names P. clandestina; the page says P. cerasi (P. clandestina is now reserved for hawthorn; older extension pages still use it). Agrees: warm days / cool humid nights, no free water needed, sulfur first, pruning for airflow, resistant varieties, avoid over-fertilising.",
}
NEW_SOURCES = {
    "Tomato___Spider_mites Two-spotted_spider_mite": [
        {"publisher": "University of Connecticut IPM", "title": "Tomato - Spider Mites", "url": "https://ipm.cahnr.uconn.edu/tomato-spider-mites/", "supports": "warm dry conditions; stippling and webbing; miticides, soaps, oils; natural enemies", "accessed": DATE},
        {"publisher": "Colorado State University Extension", "title": "Twospotted spider mite", "url": "https://agsci.colostate.edu/agbio/ipm-pests/spider-mite/", "supports": "dry conditions and drought stress favour mites; overwintering; spread by crawling / ballooning; cultural control", "accessed": DATE}],
    "Cherry_(including_sour)___Powdery_mildew": [
        {"publisher": "Utah State University Extension", "title": "Cherry Powdery Mildew in Utah", "url": "https://extension.usu.edu/planthealth/research/cherry-powdery-mildew-in-utah", "supports": "Podosphaera cerasi; warm days / cool humid nights; no free water needed; overwinters as chasmothecia; sulfur first; pruning", "accessed": DATE}],
    "Tomato___Tomato_mosaic_virus": [
        {"publisher": "Washington State University (HortSense)", "title": "Tomato: Mosaic viruses", "url": "https://hortsense.cahnrs.wsu.edu/fact-sheet/tomato-mosaic-viruses/", "supports": "spread by tools, hands and clothing; no chemical control; remove infected plants; wash hands after tobacco", "accessed": DATE}],
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": [
        {"publisher": "UC IPM Tomato Pest Management Guidelines", "title": "Tomato yellow leaf curl", "url": "https://ipm.ucanr.edu/agriculture/tomato/tomato-yellow-leaf-curl/", "supports": "Bemisia whitefly (short distance) and infected transplants (long distance); resistant varieties; rogue plants; row covers", "accessed": DATE}],
    "Tomato___Target_Spot": [
        {"publisher": "Pacific Pests, Pathogens and Weeds (Pacific Islands extension fact sheet)", "title": "Tomato target spot", "url": "https://apps.lucidcentral.org/pppw_v12/text/web_full/entities/tomato_target_spot_163.htm", "supports": "warm wet conditions; wind-blown rain; chlorothalonil / copper oxychloride / mancozeb; rotation 3 years", "accessed": DATE}],"Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": [{
    "publisher": "North Carolina State Extension", "title": "North Carolina Winegrape Grower's Guide, Chapter 8: Pest Management (leaf blight section)",
    "url": "https://content.ces.ncsu.edu/north-carolina-winegrape-growers-guide/chapter-8-pest-management",
    "supports": "caused by Pseudocercospora vitis (formerly Isariopsis clavispora); late-season; usually controlled by a standard spray program; air circulation practices", "accessed": DATE}]}


def main():
    d = json.load(open(P, encoding="utf-8"))
    for label, e in d["by_label"].items():
        for s in NEW_SOURCES.get(label, []):
            if all(x["url"] != s["url"] for x in e["sources"]):
                e["sources"].append({**s, "verification": f"full text of the leaf-blight section read {DATE}"})
        read, unread = [], []
        for s in e["sources"]:
            u = s["url"]
            if u in FULL:
                s["verification"] = (f"full text of the leaf-blight section read {DATE}" if "ncsu" in u else f"full page text read {DATE} (verbatim quotes compared with the knowledge base)")
                read.append(u)
            elif u in PARTIAL:
                s["verification"] = f"page text read {DATE}, PARTIAL: {PARTIAL[u]}"
                read.append(u)
            elif u in SUMMARY:
                s["verification"] = f"{DATE}: fetch returned only a model summary (site navigation filled the page): NOT verified"
                unread.append({"url": u, "status": "summary only"})
            elif u in FAILED:
                s["verification"] = f"{DATE}: could not be read ({FAILED[u]}); earlier search-result summary only"
                unread.append({"url": u, "status": FAILED[u]})
            else:
                s.setdefault("verification", "search-result summary only; not re-read")
        e["full_text_verification"] = {"date": DATE, "read_in_full_or_partial": read, "not_read": unread, "result": NOTES.get(label, "not assessed")}
        prev = " | ".join(x for x in (e.get("source_notes") or "").split(" | ") if "full-text check]" not in x)      # idempotent: replace an earlier note of this check
        e["source_notes"] = (prev + " | " if prev else "") + f"[{DATE} full-text check] {NOTES.get(label, '')}"
        e["externally_source_backed"] = bool(e["sources"])
    d["_note"] = (d["_note"].split(" [2026-11-16")[0] + f" [{DATE}: the full text of {sum(1 for e in d['by_label'].values() for u in e['full_text_verification']['read_in_full_or_partial'])} source pages was read via a fetch tool "
                  "(verbatim quotes compared with the KB); pages that could not be read are listed per disease and were not used. The KB text is unchanged; disagreements are recorded as notes.]")
    json.dump(d, open(P, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    n_full = sum(1 for e in d["by_label"].values() if e["full_text_verification"]["read_in_full_or_partial"])
    n_back = sum(1 for e in d["by_label"].values() if e["externally_source_backed"])
    print(f"diseases with >=1 source read in full: {n_full}/24; with any attached source: {n_back}/24")


if __name__ == "__main__":
    main()
