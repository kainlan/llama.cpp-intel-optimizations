---
type: source
title: IQ4 migration needs an unmoved destination control
status: insight
category: testing
created: 2026-12-19
updated: 2026-12-19
slug: iq4-side-twins-migration-control
---

# IQ4 migration needs an unmoved destination control

CPU IQ4_NL uses Q8_0 vector dots, while SYCL MMVQ uses Q8_1. A cross-side output change alone does not isolate a transfer bug. In the private `test-moe-iq4-migration` fixture (6b4b62f151), a static expert on the destination side has the same payload and activation as each moving expert. Compare first and repeat decode against those pre-move destination answers, separately from static arithmetic gaps and logical byte checks. This is a synthetic diagnostic, not [[sources/shift-fixed-prefix-swap-rejection]] qualification.

*Category: testing*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
