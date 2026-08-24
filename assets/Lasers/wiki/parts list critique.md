### Line-by-line

**Jetson Orin Nano Dev Kit (8GB) — $249**

Price is right (this is the standard MSRP for the Super Dev Kit). The link in the doc points to the Super variant, which is the current 2025 refresh with the boosted clocks — good choice. Two things missing around it:

- No power supply listed. The dev kit doesn't ship with one in some configurations, and for mobile use you need a barrel-jack-compatible 19V/65W brick or your DC-DC regulator from Power_Consumption.md. Either way it's a real part that should be on the BOM.
- No microSD card listed. Even if you boot from NVMe (per the SSD line), initial flashing requires SD. $10 item, easy to forget.

**Arducam IMX219 8MP autofocus 77.6° — $47.98 ×2 = $95.96**

A few concerns:

- Quantity isn't on the BOM. It's listed as one line item but you need two. Easy fix, but the budget total reflects this ambiguity.
- Autofocus is the wrong choice for a stereo vision system that learns a fixed mapping. If the lens focus drifts between Phase 1 and Phase 2, your MLP's learned geometry becomes wrong because focal length changes shift the projection. You want fixed-focus lenses locked to your working distance, or at minimum autofocus that you can disable and lock. The Arducam autofocus modules can be locked via I²C, but the doc doesn't note this as a required setup step.
- 77.6° is one specific FOV choice. The doc justifies it with "low geometric distortion" which is reasonable, but doesn't tie it to a working distance. At 77.6° HFOV with a 1280×720 active capture, working distance dictates the per-pixel resolution and therefore the floor on achievable accuracy. This should be a calculated decision, not a default.
- The link goes to the CSI version (good — CSI is faster than USB and matches the Jetson's native interface), but Latency.md still says "MJPEG over USB" for the capture stage. One of the two documents is wrong about the interface.

**Camera mounts — $11.98**

These are tripod-style 1/4"-20 mounts. They're fine _as camera-side adapters_ but they don't constrain anything on the other end. You still need:

- A rigid baseplate (extrusion, optical breadboard, or machined plate) — not on the BOM
- Tripod-thread posts or arms that lock the cameras to that baseplate at a known baseline and toe-in angle — not on the BOM
- Some way to set, measure, and re-verify the inter-camera baseline distance

As listed, this $12 line item gives you a thread interface and nothing else. Realistic mechanical cost to actually mount two cameras rigidly at a known geometry: $50–150 in extrusion, brackets, and hardware. This is a major gap.

**Helios Laser DAC — $129.90**

Correct part, correct price, correct interface. The Helios is well-supported and pyHelios works on Jetson. No complaints here other than one small note: the Helios is USB 2.0 and shares the Jetson's USB hub with anything else you plug in. Not a problem at the current BOM scale, but worth knowing.

The note "DB25" appears in Latency.md but the Helios uses an ILDA DB25 connector — make sure the galvo set you're buying has the matching ILDA input (most do, but the Amazon listing for the galvo doesn't clearly state it; see below).

**256GB NVMe SSD — $53.99**

Overspec'd for the workload. The whole project's persistent data footprint is: JetPack OS (~20 GB), Python environment (~5 GB), YOLO weights (<100 MB), training dataset (CSV, <100 MB), and trained MLP (~30 KB). Total real usage: under 30 GB. A 128 GB drive would be fine, and you could honestly run from a fast microSD ($20) for the prototype.

If you keep the NVMe, factor in that booting from NVMe on the Orin Nano requires flashing the QSPI bootloader — not a part cost, but a setup step that should be acknowledged. And it requires a Linux host machine to do the initial flash.

**Galvo 20kpps — $109.99**

This is the weakest line on the BOM. As covered in the hardware review:

- No datasheet, no manufacturer name, no published specs beyond "20 kpps"
- "20 kpps" is an ILDA-standard pattern metric, not a real performance number for tracking
- Unknown step response, settling time, linearity, thermal drift, sensor type
- Unknown driver topology (open-loop vs closed-loop)
- Unknown whether the listing actually includes the ILDA DB25 input cable or whether you have to hack one together

For ±1.5 mm accuracy claims, this part is not characterized enough to support that. For "indoor demo, single target, low expectations" it's probably fine. Either accept this as the dominant accuracy bottleneck and revise specs accordingly, or upgrade to a known-spec galvo ($300–600 range for entry-level Chinese galvos with actual datasheets, $1000+ for Cambridge Technology / ScannerMAX).

Also missing: the galvo set typically ships with its own ±15V power supply (a small AC-DC brick). If this Amazon listing includes one, the Power_Consumption.md mobile DC-DC plan replaces it. If it doesn't, you need to source ±15V differently. The listing should be checked.

**Quarton VLM-520 green laser with TTL — $60.99**

Correct part for a 5 mW Class 3R green pointer with TTL switching. But:

- 5 mW is the wrong power level for almost every application in Possible_Applications.md (see hardware review). For mosquito work, tissue culture, or any biological purpose, you need 100–1000× more power.
- The Quarton is a finished pointer module with its own housing and exit aperture. Mounting it into a galvo input path requires a mechanical bracket (not on BOM) and beam-height alignment (also not on BOM).
- TTL modulation is on/off only — no analog dimming. For applications that want variable laser power (highlighting vs marking vs zapping), you'd need a laser with analog modulation input, which the Quarton doesn't have.

**"Boxing" — listed but empty**

Just a header with no parts under it. Presumably means enclosure/case. This is a real gap:

- No project enclosure listed
- No mechanical baseplate
- No mounting hardware (screws, brackets, standoffs)
- No cable management
- No fan or ventilation (per the thermal concern in the hardware review)

For a working bench prototype: probably $50–100 in extrusion, brackets, and fans. For a mobile robot enclosure: $150–300.

**Safety glasses — $35.99**

OD4+ @ 520 nm. Fine for a 5 mW source, technically overkill per your own Laser_Safety.md which notes Class 3R doesn't strictly require eyewear. But cheap insurance, no objection. If you upgraded to a higher-power laser, the OD rating needs to scale: OD5+ for ~50 mW, OD6+ for ~500 mW, OD7+ for watts. One pair is also probably not enough — anyone in the room during operation needs them.

**RAW 1.7 (DMX+ILDA) — $1,194**

This one really shouldn't be on the main BOM. It's a fully self-contained Pangolin show laser with internal scanners, internal laser sources (Class 4), and an ILDA _input_ designed to receive show-control signals from a different DAC. It's not compatible with the rest of the system as listed — you wouldn't pair it with the separate $109 galvo because it has its own. It's also a fundamentally different product category (RGB show laser, not a tracking-targeting platform).

Either delete this line, move it to a "Future / aspirational" section with a clear note, or commit to it and rebuild the rest of the BOM around it (in which case you delete the cheap galvo, the Quarton laser, and probably reconsider the whole pointing-vs-projection design).

### What's missing from the BOM entirely

In rough priority:

1. **Mechanical frame** — aluminum extrusion or optical breadboard to hold cameras and galvo in fixed geometry. ~$50–150.
2. **Camera baseline mounting brackets** — to set and lock the two cameras at a defined separation and toe-in. ~$30–60.
3. **Galvo-to-laser optical mount** — a small breadboard or machined block that holds the Quarton aligned with the galvo input aperture at the right beam height. ~$30–80, plus possibly a beam-steering mirror.
4. **Power supplies** — barrel-jack PSU for the Jetson (or the DC-DC regulator from Power_Consumption.md), ±15V supply for the galvo amps if not included with the galvo set. $30–80.
5. **Cabling** — ILDA DB25 cable (often included with the galvo, often not), USB cables, power cables. $20–40.
6. **microSD card** — for initial Jetson flashing. $10–15.
7. **Cooling** — at minimum a 40mm or 60mm fan for the galvo amps, possibly an extra fan for the enclosure. $15–25.
8. **Camera sync hardware** (if you decide to solve this in hardware) — Arducam Camarray sync adapter or equivalent. $50–100.
9. **Test target / calibration board** — for Phase 1 distance training planes. Could be DIY (a piece of matte foamcore), but it's a real artifact the project needs.
10. **Soldering / wiring consumables** — JST connectors, hookup wire, heat shrink, etc. $20–30.

That's roughly $250–500 of unlisted hardware that the project actually requires.

### Total budget reality check

The BOM as listed (excluding the RAW 1.7) sums to roughly $700 of itemized components, but:

- One of the camera lines should be doubled (it's listed at single quantity)
- "Boxing" is empty
- The realistic additional hardware above adds another $250–500

So the honest total for a working prototype is probably **$1,200–1,500**, not the ~$700 the current line items imply.

If you go to a known-spec galvo, that's another $200–500 on top.

If you go to Class 3B/4 laser for real applications, that's another $200–800 for the laser plus a real safety setup (enclosure, interlock, key switch, emission indicator, better eyewear), call it another $300–500 in safety hardware.

### What I'd change about the spreadsheet itself

A few structural things that would make it more useful:

- Add a **Quantity** column. Some items need two (cameras).
- Add a **Status / Category** column: "Confirmed," "Aspirational," "Future upgrade," etc. Move RAW 1.7 there.
- Add an **Alternates** column. The cheap galvo and the Quarton both have realistic upgrade paths that should be visible.
- Split the BOM into sections: Compute, Vision, Laser/Optics, Power, Mechanical, Safety, Misc. The current single-table format hides the gaps (there's no Mechanical section, which is _why_ mechanical parts kept being missed).
- Add a **Risk / Note** column for each item. The cheap galvo and the autofocus cameras both deserve a note about their specific risks.
- Compute the **total honestly**. The current "Total Estimated Hardware Budget" row has no number filled in. Once you do, the gap between the listed parts and the real cost becomes visible, which forces the conversation about the missing line items.