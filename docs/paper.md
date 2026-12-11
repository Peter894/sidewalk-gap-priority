# Does Fusing Public Spatial Data Beat Crash History for Ranking Sidewalk Gaps? A Hexagonal-Grid Study Near GVSU's Downtown Campuses

**Eric Peterson**
School of Computing, Grand Valley State University, Allendale, MI, USA
CIS 635 Knowledge Discovery and Data Mining, Fall 2026

## Abstract

Cities rarely have the money to close every sidewalk gap, so someone has to decide which gaps come first. I built a decision-support prototype for the area around Grand Valley State University's Pew and Health campuses in Grand Rapids. It lays 908 hexagonal cells over about 16 km² and fuses five groups of public data on that grid: pedestrian and bicycle crash history, sidewalk and curb-ramp infrastructure, nearby destinations from OpenStreetMap, Census and CDC neighborhood measures, and distance to the two campuses. I asked two questions. Can one hexagonal grid carry points, lines and areas from different sources? And do the added sources predict later pedestrian and bicycle crashes better than crash history alone? Using spatially blocked cross-validation and a block bootstrap, with crash history from 2008 to 2014 and a held-out target of 270 crashes from 2015 to 2017, I found that fusion did not clearly help. The paired gain in rank correlation was +0.010 (95% interval −0.006 to +0.027), and the interval included zero at all five grid sizes I tried. Without crash history, the other sources recovered roughly 70 to 75 percent of the rank signal. A hand-weighted priority score that adds infrastructure need and equity found fewer later crashes than crash history alone, which shows what a planner gives up by serving other goals. The code, a data snapshot and a Streamlit demo are in the project repository.

**Keywords:** spatial data fusion, hexagonal grid, pedestrian safety, sidewalk planning, spatial cross-validation, Poisson regression

## 1 Introduction and Problem Statement

A sidewalk gap is a missing piece of walkway between two pieces that exist. The City of Grand Rapids keeps a list of flagged gaps and scores them with a rubric, but money only closes a few each year. The person who has to choose, a city planner or a Vision Zero staff member, needs a ranking they can explain.

My project area is the walk between GVSU's Pew Campus downtown and the Health Campus on Michigan Street. It is a place where students, patients and workers walk every day, and where the sidewalk network is uneven. The city's own gap list has only 51 gaps in the area, and they share six distinct rubric scores. That is a weak basis for ranking.

Crash records are the obvious place to look next. They are public, they are precise, and they point at real harm. But crashes are a lagging signal. A corner nobody walks through will show no crashes whether it is safe or not, and a corner with a long history may already have been fixed. Other public data speak to different parts of the question: where the sidewalk and ramps are missing or out of compliance, where people want to go, who lives nearby and may not have a car, and how close a cell is to the campuses.

That raises the data mining question this paper is about. These sources come in different shapes. Crashes are points, sidewalks are lines, census data are areas. They also differ in age, in coordinate systems, and in how complete they are. I wanted to know whether I could fuse them on one grid, and whether doing so earns its complexity. In plain terms: if I already have crash history, do the other sources tell me anything more about where crashes will happen?

I ask two research questions.

- **RQ1.** Can a single hexagonal grid carry point, line and area data from different public sources into one table that a model can use?
- **RQ2.** Does adding infrastructure, destination, neighborhood and campus-proximity features improve prediction of later pedestrian and bicycle crashes over crash history alone?

My contributions are these. I built a reproducible pipeline that fuses eight public datasets onto a hexagonal grid. I tested fusion against single sources with a design that holds out whole spatial blocks and reports paired differences with block-bootstrap intervals, at five grid sizes. I report a negative result plainly: fusion did not clearly beat crash history. And I built a Streamlit tool that lets a planner change the weights, see the cost of each choice, and audit the city's own gap list against the fused ranking.

## 2 Related Work

**Urban region representation learning.** The method that inspired the grid design is FlexiReg, by Sun et al. at KDD 2025 [1]. FlexiReg learns an embedding for every cell of a hexagonal grid from public data (points of interest, land use, neighboring cells and satellite imagery), then builds an embedding for any region by summing its cells weighted by how much of each cell the region covers. A third stage adds task context from text and street-view images through attention. The authors evaluate on five cities and four tasks (crime, check-ins, service calls and population) using ridge regression with ten-fold cross-validation. They report gains over eight baselines, including models that use human mobility data. The headline figure is "up to 202%" in accuracy, which comes from San Francisco population, where R² rose from 0.159 for HAFusion [2] to 0.480 for FlexiReg (Table 3 in [1]). That is a large relative gain from a low starting point.

Two findings in [1] matter for my question. First, in the ablations (Section 4.5), a variant that feeds all six feature types, including text and street-view images, into cell embedding learning did worse than a variant with four, and the authors conclude that simply adding more features does not necessarily improve embedding quality. Second, removing any single input type lowered accuracy (Section 4.6). Taken together, how sources are combined seems to matter as much as which sources are included.

I borrowed the cell-first idea and the area-overlap roll-up. I did not borrow the learned embeddings, the language model or the imagery. They would be heavy for a class prototype, and none of FlexiReg's four tasks asks whether a ranking helps a planner choose between sidewalk gaps. My question is narrower and my method is much simpler.

**Why hexagons.** Every neighbor of a hexagon is the same distance from its center, and a hexagon has no corner neighbors, which makes distance and adjacency behave more evenly than they do on a square grid [5]. A fixed grid also gives a stable row in a table for every place, which is what I need to join points, lines and areas. The cost is the modifiable areal unit problem [8]: results can change with the size and placement of the cells. I address that directly by repeating the main test at five sizes.

**Crash-based screening.** Traffic safety practice ranks locations by observed crash history, often adjusted to reduce the effect of random year-to-year swings [9]. Systemic approaches instead score locations by risk factors of the road network, because crashes at any one place are too sparse to rank reliably [10]. My comparison between crash history and fused features is a small version of that same tension.

**Evaluating spatial models.** Random cross-validation on spatial data tends to be too optimistic because neighboring cells resemble each other and end up on both sides of a split. Blocked cross-validation holds out whole regions instead [3]. When I put intervals around a metric, I resample the blocks rather than the cells, using a block bootstrap [4], so that neighbors stay together.

## 3 Data

I downloaded eight public datasets for a study box that covers both campuses and the walk between them (longitude −85.695 to −85.645, latitude 42.950 to 42.985, about 4.1 by 3.9 km). Table 1 lists them. All raw pulls were made in November 2026 with the scripts in the repository.

**Table 1. Data sources.**

| Source | Geometry | Period | Role |
|---|---|---|---|
| City of Grand Rapids crashes [11] | points | 2008 to 2017 | crash history and target |
| GRPD Traffic Crashes [12] | points | 2025 to 2026 | forward check, bicycles only |
| City sidewalk gap layer [11] | lines (51) | live snapshot, undated | infrastructure need |
| City sidewalk layer [11] | lines (12,559) | inspections 2014 to 2017 | sidewalk density |
| City curb ramps [11] | points (4,312) | live snapshot, installs 2017 to 2025 | ramp compliance |
| ACS 5-year and TIGERweb [13] | block groups | 2020 to 2024 | people features |
| CDC/ATSDR SVI 2022 [14] | tracts | ACS 2018 to 2022 | poverty, disability |
| OpenStreetMap [15] | points | snapshot, Nov 2026 | destinations, campus points |

*Crashes.* The 2008 to 2017 layer holds 23,870 crashes inside the study box. Its PEDESTRIAN and BIKE fields flag 834 pedestrian or bicycle crashes (438 pedestrian, 398 bicycle, 2 both). I split them by year: 564 in 2008 to 2014 are the training years, and 270 in 2015 to 2017 are the held-out target. The 2025 to 2026 police table has a bicycle flag but no pedestrian flag, so I use it only for a bicycle-only forward check. I dropped its rows with missing coordinates.

*Infrastructure.* The city's CONDITION and STATUS codes for sidewalks have no documentation that I could find, so I kept them raw and did not interpret them. I used only things I could measure: the length of sidewalk and of flagged gaps in each cell, the count of non-compliant or missing curb ramps, and the city's rubric score for each gap.

*Context.* Block-group counts are spread over cells by area, which assumes people are evenly spread inside a block group. That is wrong over water, rail and parks. Tract-level poverty and disability percentages are averaged over each cell weighted by overlap. Destinations are the OpenStreetMap schools, health facilities, food stores, transit stops and civic buildings within 400 m of each cell center. OpenStreetMap coverage is uneven.

**A timing problem I want to state up front.** Most of the context features describe the neighborhood as it is today, not as it was in 2015 to 2017. The census data are 2018 to 2024 and the destination snapshot is from 2026. The ramp layer is a live city file: its inspection dates run into October 2026 and some ramps were installed as late as 2025. The gap layer is also a current snapshot with no dates. Only the sidewalk layer is mostly from before or inside the target window, with inspections from 2014 to 2017. This makes my evaluation a retrospective test of whether the features line up with past crash locations. It is not a forecast, and I come back to this in Section 6.

## 4 Methodology

### 4.1 Grid and fusion

I projected everything to UTM zone 16N (EPSG:32616) so that distances are in meters. The pipeline is written in Python with GeoPandas, Shapely, pyproj, pandas and NumPy [16]. The main grid has hexagons with an 85 m center-to-vertex size, which is about 147 m flat to flat and 0.019 km² per cell. That gives 908 cells. I chose this size for neighborhood-scale detail, then tested four larger sizes (Section 5.3). Each point source is counted per cell, each line source is clipped to the cell and measured, and each area source is spread by overlap. The result is one row per cell.

### 4.2 Features

I built 20 features in five groups (Table 2). Counts and densities are log-transformed with log(1 + x), a standard way to tame skewed count data before modeling [7]. Anything built from crashes uses 2008 to 2014 only, so the 2015 to 2017 target never leaks into a feature.

**Table 2. Feature groups.**

| Group | n | Features |
|---|---|---|
| Crash history | 3 | ped/bike crashes, ped/bike injury crashes, all crashes (a traffic-activity proxy), 2008 to 2014 |
| Infrastructure | 5 | gap length, non-compliant ramps, share of ramps non-compliant, sidewalk density, max city gap score |
| Destinations | 5 | schools, health, food, transit, civic within 400 m |
| People | 5 | population density, no-vehicle households, age 65+, poverty, disability |
| Campus | 2 | distance to nearest campus, on the straight-line corridor between campuses |

The "all crashes" feature deserves a note. It counts every recorded crash, not only pedestrian and bicycle crashes, as a stand-in for how much traffic a place sees. It is built from crash data, so it sits in the crash history group.

### 4.3 Model and validation

For every feature set I fit the same model: standardized inputs into a Poisson regression with an L2 penalty (alpha = 1.0, scikit-learn [6]). The target is the count of 2015 to 2017 pedestrian and bicycle crashes in each cell. I did not tune the model for any feature set. A tuned model could favor the sets with more features, and I wanted the comparison to be about the data, not the tuning.

I validate with spatially blocked cross-validation: cells are grouped into square blocks, whole blocks are assigned to five folds, and each fold's predictions come from a model that never saw those blocks. I repeat this 20 times with different random fold assignments and average the out-of-fold predictions. I ran two versions, which I call Run A and Run B.

- **Run A** uses 800 m blocks (40 blocks at the 85 m grid) and reports the mean and standard deviation of each metric across the 20 repeats.
- **Run B** uses blocks four times the hexagon size (340 m, or 165 blocks at 85 m) and adds a block bootstrap with 2,000 resamples to put 95% intervals on each metric and on paired differences [4].

I score each model with three measures on the held-out cells. **Spearman** is the rank correlation between predicted and actual counts. **Top-10% capture** is the share of held-out crashes that fall in the 10% of cells the model ranks highest, which is how a planner with money for a few places would use the ranking. A random ranking captures about 10%. **Poisson deviance** measures how well the predicted counts fit, and lower is better.

### 4.4 Fixed scoring rules and the planner's blend

Separately from the model, I built simple scoring rules of the kind a planner could read. Each component is a percentile rank from 0 to 1. *Risk* is built from 2008 to 2014 pedestrian and bicycle crashes, with injury crashes weighted more. *Need* combines gap length, bad ramps and thin sidewalk coverage. *Equity* combines no-vehicle households, age 65+, disability and poverty. *Exposure* combines destinations, population density and closeness to campus. The app's default blend is 0.40 risk, 0.20 need, 0.15 equity and 0.25 exposure, and a planner can move every weight. These weights are my judgment, not fitted values. I also score the city's own gap rubric as a baseline.

### 4.5 The tool

The Streamlit app [16] has four tabs. *Map and ranking* shows the hexagons colored by the blend, a ranked table, a plain-language explanation of any cell, and the share of the top-10% cells that match crash history alone. *Audit city gap list* scores each of the city's 51 flagged gaps by the cells it crosses and shows where my ranking and the city's rubric disagree. *Evidence* reproduces the tables in this paper. *About and limits* lists the caveats. The app reads precomputed files, so it opens in seconds.

## 5 Experiments and Results

### 5.1 Single sources and fusion

Table 3 shows the main comparison at the 85 m grid (Run B, with intervals). Crash history alone has a rank correlation of 0.446 and captures 64.6% of held-out crashes in the top tenth of cells. Fusing all five groups gives 0.455 and 64.6%. The paired differences are small, and both intervals include zero.

**Table 3. Fusion test at the 85 m grid, 908 cells, Run B. Spearman and top-10% capture with 95% block-bootstrap intervals.**

| Feature set | Spearman | Top-10% capture |
|---|---|---|
| Crash history only | 0.446 (0.384 to 0.499) | 0.646 (0.551 to 0.723) |
| Destinations only | 0.253 (0.181 to 0.316) | 0.380 (0.282 to 0.502) |
| Fused, no crash history | 0.331 (0.281 to 0.383) | 0.438 (0.329 to 0.544) |
| All sources fused | 0.455 (0.399 to 0.504) | 0.646 (0.556 to 0.715) |
| *Fused minus crash history only* | *+0.010 (−0.006 to +0.027)* | *−0.002 (−0.031 to +0.027)* |
| *Fused without crash history minus crash history only* | *−0.111 (−0.163 to −0.063)* | *−0.203 (−0.306 to −0.112)* |

Run A, with larger blocks, tells the same story (Table 4). Crash history alone scores 0.436 and the full fusion scores 0.451. Fusion has a lower deviance than crash history (0.687 against 0.723), so its predicted counts fit slightly better even though its ranking is not clearly better. I did not put an interval on deviance, so I treat that as a lead, not a finding.

**Table 4. Run A, 800 m blocks, mean (standard deviation) over 20 repeats.**

| Feature set | n | Spearman | Top-10% capture | Deviance |
|---|---|---|---|---|
| Crash history only | 3 | 0.436 (0.012) | 0.642 (0.012) | 0.723 |
| Infrastructure only | 5 | 0.203 (0.066) | 0.178 (0.059) | 1.225 |
| Destinations only | 5 | 0.232 (0.030) | 0.345 (0.072) | 1.143 |
| People only | 5 | 0.046 (0.050) | 0.156 (0.060) | 1.263 |
| Campus only | 2 | −0.044 (0.054) | 0.076 (0.019) | 1.307 |
| All sources fused | 20 | 0.451 (0.004) | 0.639 (0.005) | 0.687 |
| Fused, no crash history | 17 | 0.309 (0.020) | 0.432 (0.048) | 1.070 |

Two further patterns show up. Of the four non-crash groups, destinations do best alone, and the people and campus groups are close to uninformative on their own. And removing any one non-crash group from the full fusion moves Spearman by no more than 0.016 (the output file `fusion_test_results.csv` has each case). Without crash history, the other sources recover 0.309 / 0.436 = 71% of the crash-history rank signal in Run A and 0.331 / 0.446 = 74% in Run B.

A caution about the paired comparison in Run A. The fused model beats crash history in all 20 repeats on Spearman (mean gain +0.015), but the 20 repeats differ only in how the blocks were assigned to folds. They share one set of 270 crashes, so "20 out of 20" is not 20 independent confirmations. The block bootstrap in Run B is the better guide, and it includes zero.

### 5.2 Fixed scoring rules

Table 5 scores simple rules against the held-out crashes. The rule that uses only 2008 to 2014 crash history is the best of them (Spearman 0.458, top-10% capture 0.633). The default blend of risk, need and exposure is worse (0.351 and 0.548). The city's gap rubric is no better than a random ranking (−0.080 and 0.050 against 0.012 and 0.159 for random), and the need score alone is negatively related to later crashes (−0.237).

**Table 5. Fixed scoring rules against 2015 to 2017 pedestrian and bicycle crashes, 85 m grid. Capture intervals are ordinary bootstrap over cells.**

| Rule | Spearman | Top-10% capture (95% interval) |
|---|---|---|
| Random | 0.012 | 0.159 (0.057 to 0.264) |
| City rubric only (max gap score) | −0.080 | 0.050 (0.029 to 0.072) |
| Infrastructure need only | −0.237 | 0.015 (0.000 to 0.060) |
| Exposure only | 0.340 | 0.415 (0.306 to 0.528) |
| Crash history only | 0.458 | 0.633 (0.543 to 0.707) |
| Blend: risk, need, exposure | 0.351 | 0.548 (0.439 to 0.630) |
| Need plus exposure, no crash history | 0.169 | 0.189 (0.097 to 0.261) |

I want to be careful about what these numbers say. The city rubric and my need score were never meant to predict crashes. They measure whether a gap is missing, not whether someone was hit. So a low score here is not a mistake in the rubric. It shows that crash locations and flagged gaps are different places. The exposure rule is also partly built from the all-crash count, so it is not independent of crash records.

### 5.3 Grid size

Figure 2 and Table 6 repeat the Run B comparison at five hexagon sizes. At no size is the fused model clearly better than crash history alone, on either measure. Removing crash history is clearly worse on rank correlation at every size, and clearly worse on top-10% capture at 85, 150 and 200 m. The intervals widen as the grid gets coarser, because there are fewer cells and fewer blocks: 16 blocks at 300 m and 11 at 400 m. I trust those two rows least.

![Figure 1. Study area. Hexagons are shaded by 2015 to 2017 pedestrian and bicycle crashes. Blue lines are the 51 city-flagged gaps. Dashed circles are 800 m from each campus point.](docs/figures/fig1_study_area.png)

![Figure 2. Fused minus crash-history-only, with 95% block-bootstrap intervals, at five hexagon sizes (center to vertex). Zero means no difference.](docs/figures/fig2_fusion_differences.png)

**Table 6. Fused minus crash history only, by hexagon size (95% interval).**

| Size (m) | Cells | Blocks | Spearman difference | Top-10% capture difference |
|---|---|---|---|---|
| 85 | 908 | 165 | +0.010 (−0.006 to +0.027) | −0.002 (−0.031 to +0.027) |
| 150 | 297 | 64 | +0.023 (−0.004 to +0.051) | −0.019 (−0.089 to +0.045) |
| 200 | 175 | 42 | +0.005 (−0.047 to +0.055) | −0.009 (−0.074 to +0.062) |
| 300 | 84 | 16 | +0.007 (−0.044 to +0.057) | +0.007 (−0.100 to +0.087) |
| 400 | 45 | 11 | +0.023 (−0.057 to +0.152) | −0.015 (−0.123 to +0.121) |

### 5.4 A check on recent bicycle crashes

The 2025 to 2026 police table lets me ask whether the same features still line up with crash locations about a decade later. There are 118 bicycle crashes inside my cells, in 84 of 908 cells. Using the Run A design with this target, crash history alone scores 0.322 on Spearman and 0.560 on top-10% capture. The full fusion scores 0.312 and 0.528, and it is better than crash history in only 15% of the repeats on capture. Without crash history, the fusion drops to 0.130 and 0.226. The fixed rule built from all 2008 to 2017 history scores 0.357 and 0.562, and the blend scores 0.293 and 0.449.

So the pattern holds: crash history is hard to beat, and the other sources carry weaker signal. I treat this as a robustness check, not a confirmation. The old and new crash tables are different sources, and I did not verify that their definitions and coverage match. The target is bicycles only, and 118 crashes is a small sample.

### 5.5 What the planner gives up

A priority score has more jobs than predicting crashes. Figure 3 and the app show the trade. I sweep the weight on crash risk from 0 to 1 and split the rest among need, equity and exposure in their default proportions. At zero weight on risk, the top 10% of cells hold 24% of the held-out crashes, and the top 20% of cells hold 50% of the city's flagged gap length. At a weight of one, those become 64% and 10%. The default weight of 0.40 sits between them (50% and 12.5%). The overlap is the point: the places with a crash history and the places with flagged gaps are mostly not the same places. A planner who wants both has to pick a weight, and the app makes that choice visible.

![Figure 3. As the weight on crash risk rises, the blend captures more held-out crashes and covers less of the city-flagged gap length and fewer bad ramps.](docs/figures/fig3_tradeoff.png)

## 6 Discussion and Limitations

**What I can and cannot claim.** On this study area, with this target, adding infrastructure, destination, neighborhood and campus features did not clearly improve on crash history. Fusion is still useful here, in two ways I can support. It lets me describe places with little or no crash history: without it, 71 to 74% of the rank signal is still there. And it lets a planner see, on one map, how crash risk, flagged gaps, ramps and equity line up. I cannot claim that the blend finds the gaps that most need to be built. The target is police-reported crashes, which measure where crashes were recorded, not where people would walk if the sidewalk existed.

**Limitations.**

1. *Timing.* As Section 3 says, nearly every context feature postdates the target years. A ramp installed after 2017 counts in my features in its current condition, even though it did not exist during the target years. The test shows whether today's neighborhood features line up with past crashes. It does not show that they would have predicted them. A true forecast would need features dated before the target window.
2. *Exposure and reporting.* Crashes need people to be walking and a report to be filed. Places few people walk show few crashes. The crash history features may be partly a measure of exposure, which would help them in my test for the wrong reason.
3. *Small sample.* There are 270 held-out crashes in 144 cells. About 84% of cells have none. Differences between close scores are within noise, and the top-10% capture measure is noisy at the smallest grid size.
4. *Blocks without buffers.* I hold out whole blocks but leave no gap between held-out and training blocks, so cells on either side of a block edge are still neighbors. My intervals are probably somewhat too narrow.
5. *Grid and interpolation.* Results depend on cell size [8], and counting a point in one cell ignores the cells next to it. Spreading census counts by area is crude near the river, rail and freeways. Block-group figures have margins of error that I did not carry through. Poverty and disability are tract-level.
6. *Source quality.* OpenStreetMap coverage is uneven. The campus anchors are OpenStreetMap points. The straight-line campus corridor is not a real walking route. The city's condition codes are undocumented.
7. *Many comparisons, no adjustment.* I report many intervals and made no correction for multiple comparisons. I regard the one pre-specified comparison, fused against crash history at the main grid size, as the main result.
8. *Weights are judgment.* The blend weights are mine. The tool shows the cost of each choice but does not tell a planner which choice is right.
9. *No causal claim.* Ranking cells by past crashes does not tell us what a new sidewalk would change.

## 7 Conclusion and Future Work

A single hexagonal grid worked as a fusion layer. I could put crashes, sidewalks, ramps, census areas and destinations into one table of 908 rows and run the same model across feature groups (RQ1). On the second question, the answer is mostly no. Adding the other sources did not clearly improve prediction of 2015 to 2017 pedestrian and bicycle crashes over crash history alone, with a paired Spearman gain of +0.010 (−0.006 to +0.027), and that held at five grid sizes and in a check on recent bicycle crashes (RQ2). The other sources still carry about 70 to 75 percent of the rank signal on their own, and they let a planner weigh crashes against infrastructure need and equity. When a city has only 51 flagged gaps and a rubric that gives them six distinct scores, I think that is worth having.

Next I would do these things, none of which I have yet done:

- Rebuild the context features from layers dated before 2015, so the test becomes a real forecast.
- Try tree ensembles, which can capture interactions that a linear Poisson model cannot, and compare them under the same blocked design with a buffer between blocks.
- Cluster cells into profiles (high crash with good infrastructure, low crash with poor infrastructure) as a way to separate "dangerous now" from "would be used if built".
- Add a walking count or a proxy for it, such as transit boardings, to get at exposure directly.
- Ask the city whether its crash tables are filtered and what its condition codes mean.

**Code and demo.** The repository holds the download scripts, the cleaning and feature code, every evaluation script, the saved result tables behind each table above, the processed data snapshot and the Streamlit app. The README lists the commands to reproduce each table. Repository: [github.com/Peter894/sidewalk-gap-priority](https://github.com/Peter894/sidewalk-gap-priority).

## References

[1] F. Sun, Y. Chang, E. Tanin, S. Karunasekera, and J. Qi, "FlexiReg: Flexible urban region representation learning," in *Proc. 31st ACM SIGKDD Conf. Knowledge Discovery and Data Mining V.2 (KDD '25)*, 2025, pp. 2702–2713. [doi:10.1145/3711896.3736965](https://doi.org/10.1145/3711896.3736965)
[2] F. Sun, J. Qi, Y. Chang, X. Fan, S. Karunasekera, and E. Tanin, "Urban region representation learning with attentive fusion," in *Proc. IEEE Int. Conf. Data Engineering (ICDE)*, 2024, pp. 4409–4421. [arXiv:2312.04606](https://doi.org/10.48550/arXiv.2312.04606)
[3] D. R. Roberts *et al.*, "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," *Ecography*, vol. 40, pp. 913–929, 2017. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881)
[4] H. R. Künsch, "The jackknife and the bootstrap for general stationary observations," *Ann. Statist.*, vol. 17, no. 3, pp. 1217–1241, 1989. [doi:10.1214/aos/1176347265](https://doi.org/10.1214/aos/1176347265)
[5] C. P. D. Birch, S. P. Oom, and J. A. Beecham, "Rectangular and hexagonal grids used for observation, experiment and simulation in ecology," *Ecological Modelling*, vol. 206, pp. 347–359, 2007. [doi:10.1016/j.ecolmodel.2007.03.041](https://doi.org/10.1016/j.ecolmodel.2007.03.041)
[6] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011. [jmlr.org](https://jmlr.org/papers/v12/pedregosa11a.html)
[7] J. Han, J. Pei, and H. Tong, *Data Mining: Concepts and Techniques*, 4th ed. Morgan Kaufmann, 2022. [shop.elsevier.com](https://shop.elsevier.com/books/data-mining/han/978-0-12-811760-6)
[8] S. Openshaw, *The Modifiable Areal Unit Problem*, CATMOG 38. Norwich, UK: Geo Books, 1984. [qmrg.org.uk/catmog](http://www.qmrg.org.uk/catmog/)
[9] American Association of State Highway and Transportation Officials, *Highway Safety Manual*, 1st ed., 2010. [store.transportation.org](https://store.transportation.org/)
[10] L. Preston, R. Storm, J. Bennett, and B. Wemple, *Systemic Safety Project Selection Tool*, FHWA-SA-13-019, Federal Highway Administration, 2013. [highways.dot.gov](https://highways.dot.gov/safety/data-analysis-tools/systemic/systemic-safety-project-selection-tool)
[11] City of Grand Rapids, Engineering, open data services: sidewalk gaps and ramps ([MapServer](https://maps.grcity.us/arcgis/rest/services/ArcGIS_Online/ENG_CGR_Sidewalks/MapServer)), sidewalks ([FeatureServer](https://services2.arcgis.com/L81TiOwAPO1ZvU9b/arcgis/rest/services/CGR_Sidewalks/FeatureServer/0)), and crash data 2008 to 2017 ([FeatureServer](https://services2.arcgis.com/L81TiOwAPO1ZvU9b/arcgis/rest/services/CGRCrashData/FeatureServer/0)). Accessed Nov. 2026.
[12] Grand Rapids Police Department, Traffic Crashes ([FeatureServer](https://services2.arcgis.com/L81TiOwAPO1ZvU9b/arcgis/rest/services/Traffic_Crashes/FeatureServer/0)). Accessed Nov. 2026.
[13] U.S. Census Bureau, American Community Survey 5-year estimates and TIGERweb block-group boundaries ([api.census.gov](https://api.census.gov/data.html)). Accessed Nov. 2026.
[14] CDC/ATSDR, Social Vulnerability Index 2022 ([atsdr.cdc.gov](https://www.atsdr.cdc.gov/place-health/php/svi/index.html)). Accessed Nov. 2026.
[15] OpenStreetMap contributors, data under the Open Database License, retrieved through the Overpass API ([openstreetmap.org](https://www.openstreetmap.org/copyright)). Accessed Nov. 2026.
[16] Software used (all open source): [GeoPandas](https://geopandas.org), [Shapely](https://shapely.readthedocs.io), [pyproj](https://pyproj4.github.io/pyproj), [pyogrio](https://pyogrio.readthedocs.io), [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org), [Folium](https://python-visualization.github.io/folium), [pydeck](https://deckgl.readthedocs.io), [Streamlit](https://streamlit.io), [Matplotlib](https://matplotlib.org), [python-docx](https://python-docx.readthedocs.io) and [pytest](https://pytest.org). Scikit-learn is cited separately as [6]. Versions are in the repository's `requirements.txt`.
