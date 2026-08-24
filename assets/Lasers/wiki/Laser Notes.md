![[Pasted image 20260518103334.png|799]]

*How the galvanometer moves based off of voltage*

### Pricing of Lasers and Capabilities
**Tier 2 — $20–80: decent single-color modules with TTL modulation**

This is your sweet spot for a first build. Green 520nm is the right choice (most visible to the human eye for a given power level), 50–100mW is plenty for indoor projection on a dark wall, and you want one with a real TTL input — meaning you can blank the beam digitally at tens to hundreds of kHz. The Lasermate LJP-T series, for example, offers TTL modulation up to 100kHz which is way more than you need for galvo scanning. [Lasermate](https://lasermate.com/lasers/laser-modules/high-performance/ljp-t-series/)

What you're getting at this tier: a usable beam, working modulation, a stable mount-friendly cylinder. What you're not getting: tight wavelength specification, low noise, well-corrected beam shape, or color (it's one wavelength).

**Tier 3 — $100–300: better single-color, or entry-level RGB combined modules**

Here you start seeing RGB modules — three diodes (red 638nm, green 520nm, blue 450nm) combined through dichroic mirrors into a single white-capable beam. A 1W RGB module for laser light projectors runs around $149 at the AliExpress/eBay end of the market. Lower-power 200–500mW RGB modules with TTL modulation sit in similar territory. [AliExpress](https://www.aliexpress.com/i/4001199286054.html)[eBay](https://www.ebay.com/shop/laser-module-rgb?_nkw=laser+module+rgb)

What you gain: color. You can now draw colored vector graphics, blend to white, do animations with multiple colors. What's still meh: alignment between the three diodes drifts with temperature, the dichroic optics in cheap modules aren't great, and the modulation isn't always truly independent per channel.

**Tier 4 — $300–1000: real projector-grade RGB modules**

This is where you get genuinely independent TTL or analog modulation per color channel, better-collimated combined beams, higher total power (3–6W), and cleaner color mixing. A LASER TREE 10W RGB module — 3W red at 638nm, 3W green at 520nm, 4W blue at 450nm, with TTL or analog modulation — runs around $500. At this point your beam quality, modulation cleanliness, and thermal stability are all good enough that the limiting factor in your projector becomes your galvos and your software, not the laser. [LASER TREE](https://lasertree.com/products/laser-tree-10w-rgb-diode-laser-module-with-ttl-or-analogue-modulation)

**Tier 5 — $1,000+: scientific / OEM-grade modules**

Newport, Coherent, Lasermate's higher lines, Power Technology. You're paying for: tight wavelength specification (±1nm vs ±10nm on cheap diodes), built-in temperature stabilization (PID-controlled TEC), very high precision current sources and PID temperature controllers built into the module, calibrated power, low noise, long lifetime, traceable specs, CE/FDA compliance documentation, and beam quality good enough for confocal microscopy, interferometry, or lithography. Way overkill for a laser show. Worth it if you're doing science.

**Class 1** — under 0.4 mW visible, or any power if fully enclosed (a laser printer has a Class 4 laser inside a Class 1 enclosure). Safe under all reasonably foreseeable conditions, including looking directly into the beam with optical instruments. Your CD player is Class 1.

**Class 1M** — same energy limit as Class 1 for unaided viewing, but unsafe if you use a magnifier or telescope that concentrates the beam onto your retina. The "M" is for "magnification."

**Class 2** — visible only (400–700 nm), under 1 mW. Relies on your blink reflex (about 0.25 seconds) to protect you. Most laser pointers used to be Class 2. Looking briefly is okay; staring is not.

**Class 2M** — Class 2 limit unaided, dangerous with optics.

**Class 3R** — up to 5 mW visible (higher for some invisible wavelengths). The "R" is "reduced risk." Class 3R lasers like laser pointers and laser scanners pose a higher safety risk than previous classes but are still considered safe when handled carefully. Eye injuries may occur from directly viewing the beam, especially with optical instruments, but a brief eye exposure generally won't harm your eyes. This is the highest class most hobbyists should use without formal training. [Laserax](https://www.laserax.com/blog/laser-safety-laser-classes-explained)

**Class 3B** — 5 mW to 500 mW. Direct viewing is an instant eye hazard. Diffuse reflections (off a matte wall) are generally safe. Specular reflections (off a mirror, watch, glass) are dangerous. Eye protection mandatory. Beam stop, key switch, and warning labels required by law to sell as a US product. **This is where most hobbyist laser projector modules live.**

**Class 4** — above 500 mW. Direct, specular, _and_ diffuse reflections can all be hazardous. Skin burns. Fire hazard. Requires interlocks, warning systems, controlled access, and an LSO (Laser Safety Officer) in most regulatory frameworks. **Real laser show projectors are virtually always Class 4.**