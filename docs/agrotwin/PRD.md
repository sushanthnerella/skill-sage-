# AgroTwin: Product and Research Requirements

**Full title:** AgroTwin: Joint Yield and Price Risk for Crop and Mandi Decisions in a Virtual Farm

**Status:** Draft for approval, 24 December 2026. Nothing has been built and there are no results yet.

## 1. Summary

AgroTwin is a virtual farm that answers one question for an Indian farmer: *what should I grow this season, and where should I sell it, given that both the harvest and the price are uncertain?*

It has two outputs:

1. **A research paper** that tests whether modelling yield and price risk together leads to better decisions than modelling them separately.
2. **A working prototype** where a user sets up a farm, plays through a season and sees the profit range, risks and ranked mandis. It also shows the paper's results.

## 2. Problem

Most crop tools stop at a yield number, which does not tell a farmer what they will earn. Income depends on yield, price, transport and cost together.

Yield and price can also be linked. A regional drought may cut a farmer's harvest and raise prices at the same time. For yield $Y$ and price $P$:

$$E[Y \cdot P] = E[Y]\,E[P] + \mathrm{Cov}(Y, P)$$

A system that predicts the two separately drops the covariance term. It can misjudge both average income and the chance of a bad year.

## 3. Research question and hypotheses

> **Does modelling yield and price risk jointly give better crop and mandi decisions than modelling them separately?**

| ID | Hypothesis | Measured by |
|---|---|---|
| H1 | Joint modelling improves decisions compared with separate modelling | Realised profit, regret and worst-season profit |
| H2 | Joint modelling gives more accurate profit ranges | Interval coverage and CRPS (a score for probability forecasts) |
| H3 | Choosing a mandi on net price beats selling at the nearest one | Realised net price per quintal |

**H1 may be false.** One study of Indian farmers reportedly found that this natural hedge had only a marginal effect, about 5% (R4). A carefully measured "no benefit" is still a finding, and we will report it.

## 4. What is new, and what is not

This is a provisional position. It comes from a short search that relied on result summaries, because the full papers could not be opened. Milestone M0 must confirm it before any novelty claim is made.

| Work | What it appears to cover | What appears to be missing |
|---|---|---|
| R1: digital twin with crop recommendation | Crop scenarios and recommendation | Prices and mandis |
| R2: digital twin for crop sales | Quality, quantity, prices and when to sell | Linked yield risk, historical test |
| R3: crop simulation with CVaR | Risk-aware crop management under uncertain weather | Mandi choice, joint price model |
| R4: hedging by Indian farmers | Link between farm yield and price | Crop or mandi recommendation |

**Claim we hope to support:** a reproducible season-by-season test, on Indian data, of whether joint yield and price modelling improves crop and mandi decisions.

**Claims we will not make:** the first agricultural digital twin, the first crop recommender, or that combining several modules is itself a contribution.

**On the term "digital twin":** a true twin is kept in step with a real farm. Version 1 is not, so the paper will call it a *virtual farm*.

## 5. Goals and limits

**Goals**

- Answer the research question using real historical yields and prices.
- Provide a prototype that a non-expert can use without training.
- Let another person rebuild every table and figure with one command.

**Not in version 1**

- Live sensors, satellite images, disease detection or a 3D farm.
- Advice for real farmers without expert review and field testing.
- Coverage of all India.

**This project fails if**

- simulated results are presented as real ones;
- information from after the decision date enters a prediction;
- an input appears to matter when it has no effect on the result.

## 6. Scope

| Item | Version 1 |
|---|---|
| Region | 6 to 10 districts in Andhra Pradesh and Telangana, chosen by data coverage |
| Core crops | Rice, maize, cotton, sorghum |
| Extra crops, if feasible | Groundnut, chickpea |
| Season | Kharif first, then rabi if data allows |
| Decision 1, at sowing | Which crop to grow |
| Decision 2, at harvest | Which mandi to sell in |

- **Core crops** are built into the AquaCrop-OSPy 3.1.2 simulator, which we checked directly.
- **Groundnut and chickpea are not built in.** They need published crop parameters or a different simulator.
- **Tomato is excluded from the experiments.** It can be simulated, but the ICRISAT district data appears to group vegetables together, leaving no real tomato yields to check against.

## 7. Users

| User | Need |
|---|---|
| Researcher or reviewer | Check the method and reproduce the results |
| Student or agricultural adviser | Explore how weather, crop and mandi affect income |
| Farmer, through an adviser | A plain-language comparison with its uncertainty |

## 8. How it works

```text
Farm + location + sowing date
            |
   Weather scenarios (past seasons)
        |                 |
   Yield model       Price model
        |                 |
        +-- Joint model --+     <- research contribution
                 |
     Profit range per crop and mandi
                 |
       Recommendation + reasons
```

| Module | Version 1 approach |
|---|---|
| Weather | Daily NASA POWER data. Past seasons serve as equally likely scenarios for the coming one. |
| Yield | AquaCrop simulation, then a statistical correction fitted to district yields after removing the long-term trend. |
| Price | Harvest-period price distribution per crop and mandi, using season, recent prices and the support price if announced by the decision date. |
| Joint model | Gaussian copula linking yield and price errors, pooled across districts and shrunk towards zero because there are few seasons. |
| Decision | Highest average profit by default, with an option that weights the worst 20% of outcomes (CVaR). |

**Profit per acre** = yield × (mandi price − transport cost per quintal) − growing cost

**Choosing a mandi:** under this formula, the best mandi is the one with the highest price after transport, whatever the yield. Fixed trip costs would change that, so they are tested as a variation.

### Soil inputs

The simulator responds to soil type, water and irrigation. Its code contains **no** nitrogen, phosphorus, potassium or pH response. Version 1 will therefore show those values only as a separate soil note, labelled "does not affect the yield estimate". They can enter the yield model later if a validated relationship is found.

## 9. Data

| Need | Candidate source | Known limits |
|---|---|---|
| Weather | [NASA POWER](https://power.larc.nasa.gov/) | Coarse grid, not farm-level |
| District yields | [ICRISAT District Level Data](https://data.icrisat.org/dld/), extended with government statistics | ICRISAT reportedly ends in 2017 |
| Mandi prices and arrivals | Agmarknet, through the CEDA Ashoka archive | Reportedly from 2003. Needs a free key and is for non-commercial use. |
| Growing costs | Government cost-of-cultivation reports | Likely state averages |
| Support prices | Government announcements | Announcement dates must be recorded |
| Soil | Public soil map, to be selected in M1 | Approximate |
| Transport | Distance × a stated cost rate | An assumption, so it is varied in tests |

Coverage, access and licences are unconfirmed until M1. If a licence forbids sharing the raw data, we will publish download scripts and checksums instead.

**Expected sample size:** roughly 15 to 20 overlapping seasons. This is the study's main statistical weakness, because districts in the same year share weather and prices and are not independent.

## 10. Experiment

For each test season, every method sees only what was available on the sowing date. It picks a crop, then picks a mandi at harvest using prices known by then. The choice is scored using that season's actual district yield and mandi price.

| ID | Method | Purpose |
|---|---|---|
| B0 | Crop with the largest local area last season, sold at the nearest mandi | Current practice |
| B1 | Highest expected yield relative to that crop's local average | Yield-only tools |
| B2 | Highest average past profit | Simple but strong baseline |
| B3 | Single-number yield and price forecasts | Typical pipeline |
| B4 | Yield and price ranges, modelled separately | **Main comparison** |
| B5 | Yield and price ranges, modelled jointly | **Our method** |
| Best possible | Best choice in hindsight | Used to calculate regret |

**B4 and B5 must use identical yield and price models.** The link between them is the only difference, so any gap comes from joint modelling.

**Rules**

- Train on earlier seasons and test on later ones. Never split seasons at random.
- Fix the main measure, average regret in ₹/acre, before looking at test results.
- Compute confidence intervals by resampling whole years.
- Report how often B4 and B5 choose differently. If they rarely do, H1 cannot show much.
- Repeat with different transport rates, growing costs and risk settings.
- Compare only crops that are commonly grown in the district.

**Limits to state in the paper**

- District averages hide differences between farms, and farm yields vary more.
- Crops are grown where they suit the land, so a district's yield for a crop may not apply to every farm there.
- We assume one farmer's choice does not change the price. This would fail if many followed the same advice.

## 11. Prototype requirements

| ID | Requirement | Priority |
|---|---|---|
| F1 | Enter district, area, soil type, irrigation and sowing date | Must |
| F2 | Move through the season and see growth stage, soil water, weather and stress | Must |
| F3 | Compare crops by expected profit and likely range | Must |
| F4 | Rank mandis by price after transport | Must |
| F5 | Explain each recommendation in plain language, with its main risk | Must |
| F6 | Show the paper's results from saved experiment files | Must |
| F7 | Label every value as measured, simulated, predicted or assumed | Must |
| F8 | Try "what if" cases such as drought or late sowing | Should |
| F9 | Replay a past season and compare the advice with what happened | Should |
| F10 | Telugu and Hindi interface | Later |

Example layout. **All values are placeholders, not results.**

```text
+--------------+---------------------------+--------------------+
| MY FARM      | SEASON                    | RECOMMENDATION     |
| District     | Sow --o------------ Harvest| Crop: <crop>       |
| Area         | Stage: <stage>            | Likely profit:     |
| Soil type    | [ farm view ]             | <low> to <high>    |
| Irrigation   | [ soil water chart ]      | Main risk: <risk>  |
| Sowing date  | [ rain and temperature ]  | Mandis: 1. 2. 3.   |
+--------------+---------------------------+--------------------+
| Farm | Compare crops | Replay a past season | Paper results   |
+---------------------------------------------------------------+
```

If the ranges for two crops overlap heavily, the app says there is no clear winner.

## 12. Technology and reproducibility

- **Stack:** Python 3.11, pandas, scikit-learn, AquaCrop-OSPy and Streamlit. One language keeps setup simple.
- **Hardware:** an ordinary laptop, with no GPU.
- **Setup:** pinned package versions, fixed random seeds and a Docker image.
- **Data:** every file has a recorded source, date, licence and checksum.
- **One command:** `make reproduce` rebuilds all tables and figures from the saved data.
- **Offline demo:** a small, clearly labelled synthetic dataset runs without keys or internet. It is never used for the paper's claims.
- **Automated tests:** units (acre and hectare, quintal and tonne), profit calculations and leakage of future data.

## 13. Approaches considered

| Approach | Strength | Weakness |
|---|---|---|
| Machine learning only | Quick to build | Too few seasons, and no day-by-day farm to show |
| **Simulator with statistical correction (recommended)** | Works with limited data and explains the season | Needs calibration |
| Deep or decision-focused learning | Newer method | Likely to overfit 15 to 20 seasons |

## 14. Milestones

| Stage | Deliverable | Pass condition |
|---|---|---|
| M0 Literature | Review based on full papers | No existing work already answers the question |
| M1 Data | Coverage report and saved data | At least 12 overlapping seasons, 3 crops and 5 districts |
| M2 Link check | Measured link between yield and price, training seasons only | Decide whether H1 leads the paper |
| M3 Models | Yield, price and joint models | Yield and price models beat a simple historical average |
| M4 Experiment | All methods compared | Results rebuild with one command |
| M5 Prototype | Working app | All "Must" requirements pass |
| M6 Paper | Draft, code and data package | A second person reproduces the results |

**If M1 fails,** widen the region or change the crops before building models.

**If M2 finds almost no link,** make the paper about when joint modelling matters, or lead with mandi choice (H3).

## 15. Main risks

| Risk | Response |
|---|---|
| Similar work already exists | Finish M0 before modelling |
| Too few seasons for a firm conclusion | Resample by year, report the uncertainty and avoid strong claims |
| Mandi data has gaps or errors | Written cleaning rules, and results with and without repaired data |
| Simulator does not match local yields | Calibrate on training seasons and report the error |
| Users treat output as professional advice | Show ranges and a clear research-prototype notice |

## 16. Definition of done

- Each hypothesis has an answer with its uncertainty, whether or not it favours our method.
- A second person can reproduce every table and figure from the instructions.
- The prototype meets every "Must" requirement.
- Every number in the paper traces back to a saved result file.

## 17. Open decisions

1. **Venue and deadline.** This draft assumes a conference paper. A journal would probably need more regions and seasons.
2. **Repository.** This one also holds FORGE-3D on another branch. A separate `agrotwin` repository would be cleaner for a paper's code release.
3. **Name.** A quick search found no agricultural project called AgroTwin. Check trademarks, app stores and Google Scholar before publishing.

## References to verify in M0

- **R1.** *Precision Agriculture Revolution: Integrating Digital Twins and Advanced Crop Recommendation for Optimal Yield.* [arXiv:2502.04054](https://arxiv.org/abs/2502.04054)
- **R2.** Digital twin for crop sales. [CEUR-WS Vol. 3390, Paper 5](https://ceur-ws.org/Vol-3390/Paper5.pdf)
- **R3.** Crop management using APSIM simulation and CVaR. [arXiv:2208.04840](https://arxiv.org/abs/2208.04840)
- **R4.** *Does hedging in futures market benefit Indian farmers?* [ResearchGate](https://www.researchgate.net/publication/265969172_Does_hedging_in_futures_market_benefit_Indian_farmers)
