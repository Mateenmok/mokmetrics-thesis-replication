"""Render the seven numbered figures and seven tables of the senior thesis."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GREEN, RUST, INK, GRID = "#245442", "#975136", "#172a25", "#d7dfdb"
CASES = {"KC": "Kansas City", "HOU": "Houston", "COL": "Colorado"}
CONTRASTS = {
    "balanced_obp": "Balanced OBP",
    "hr_for_single": "Home run\nfor single",
    "double_for_single": "Double\nfor single",
    "other_nonhit_for_k": "Other nonhit\nfor strikeout",
    "speed_plus_group_attempts": "Speed and\nsteal activity",
}

def frame(path):
    return pd.read_csv(path, float_precision="round_trip")

def configure():
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.axisbelow": True, "axes.labelcolor": INK, "text.color": INK})

def save(fig, directory, number):
    fig.savefig(directory / f"figure_{number}.pdf", bbox_inches="tight", pad_inches=.06,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=10, weight="bold")
    ax.grid(axis="y", color=GRID, lw=.65)

def tab(directory, number, header, rows):
    with (directory / f"table_{number}.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)

def history(out, team_file, d):
    slots = frame(d / "f2_opportunities.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.75), layout="constrained")
    for ax, field, title, label, limits in zip(
        axes, ["pa_per_game", "risp_pct"], ["A  Batting frequency", "B  Runners in scoring position"],
        ["Plate appearances per team game", "Share of plate appearances"], [(3.6, 4.8), (17, 28)]
    ):
        panel(ax, title)
        ax.plot(slots.position, slots[field], "-o", color=GREEN, ms=4.7)
        ax.set(xlim=(.65, 9.35), xticks=range(1, 10), xlabel="Batting position", ylabel=label, ylim=limits)
    axes[1].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    save(fig, out, "2_1")
    hits = frame(d / "f2_conversion_hit.csv")
    speed = frame(d / "f2_conversion_speed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.02), layout="constrained")
    for ax, title in zip(axes, ["A  Starting base and hit type", "B  Speed and immediate scoring"]):
        panel(ax, title)
        ax.set(ylim=(-4, 105), yticks=range(0, 101, 20))
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    for hit, mark, color, offset in [("Single", "o", RUST, -.075), ("Double or triple", "s", GREEN, .075)]:
        h = hits[hits.hit == hit]
        axes[0].scatter(h.runner_base + offset, 100*h.scored_on_play/h.n, marker=mark, c=color, label=hit)
    axes[0].set(xticks=[1, 2, 3], xticklabels=["First", "Second", "Third"], xlim=(.55, 3.45),
                xlabel="Runner’s base before hit", ylabel="Runner scored on the play")
    for key, label, style, color in [
        ("score_from_second_single", "Second, single", "o-", RUST),
        ("score_from_first_double", "First, double", "s-", GREEN)
    ]:
        s = speed[speed.outcome == key].sort_values("quintile")
        error = 100 * np.array([s.adjusted-s.lo, s.hi-s.adjusted])
        axes[1].errorbar(s.quintile, 100*s.adjusted, yerr=error, fmt=style, color=color,
                         lw=1.1, ms=4, capsize=2.4, label=label)
    axes[1].set(xticks=range(1,6), xticklabels=[f"Q{i}" for i in range(1,6)], xlabel="Sprint Speed quintile")
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.25), ncol=2, frameon=False, fontsize=7.3)
    save(fig, out, "2_2")
    if team_file is None:
        shutil.copyfile(DATA / "exhibits" / "figure_3_1_published.pdf", out / "figure_3_1.pdf")
        # The paper reports these two rows to display precision. Raw-mode values come from licensed inputs.
        case_study = json.loads((d / "team_benchmarks.json").read_text())["case_study"]
        rows = [[{"WSH": "Washington", "TEX": "Texas"}[r["team"]], f"{r['wrc_plus']:.1f}",
                 f"{r['baseruns']:.2f}", f"{r['actual']:.2f}"] for r in case_study]
        rows.sort(key=lambda row: row[0] == "Texas")
    else:
        team = frame(team_file)
        if len(team) != 90 or team.duplicated(["season", "team_id"]).any():
            raise ValueError("Expected 90 unique MLB team-seasons")
        actual = team.runs/team.games
        fig, axes = plt.subplots(1, 2, figsize=(7,3.05), layout="constrained", sharey=True)
        for ax, field, title, label in zip(axes, ["wrc_plus","baseruns_official_per_game"],
                                          ["A  Batting quality","B  Scoring benchmark"],
                                          ["Team wRC+","Offensive BaseRuns per game"]):
            panel(ax, title)
            ax.scatter(team[field], actual, s=16, c=GREEN, alpha=.67, edgecolors="none")
            ax.set(xlabel=label, ylim=(2.85,5.65))
            ax.text(.04,.94, f"r = {team[field].corr(actual):.3f}", transform=ax.transAxes, va="top")
        x = np.array([team.wrc_plus.min(), team.wrc_plus.max()])
        axes[0].plot(x, np.polyval(np.polyfit(team.wrc_plus, actual, 1), x), color=RUST, label="Fitted line")
        axes[0].set_ylabel("Actual runs per game")
        axes[1].set_xlim(2.85, 5.65)
        axes[1].plot([2.85,5.65], [2.85,5.65], color=RUST, label="Actual = expected")
        for ax in axes: ax.legend(frameon=False, fontsize=8, loc="lower right")
        save(fig, out, "3_1")
        rows = []
        for team_id, label in [(120,"Washington"), (140,"Texas")]:
            r = team[(team.season == 2026) & (team.team_id == team_id)].iloc[0]
            rows.append([label, f"{r.wrc_plus:.1f}", f"{r.baseruns_official_per_game:.2f}", f"{r.runs/r.games:.2f}"])
    tab(out, "3_1", ["Team","wRC+","BaseRuns/game","Actual runs/game"], rows)

def field_table(out):
    field = frame(DATA / "model" / "validation_field.csv.gz")
    labels = {"league": "League-average benchmark", "same_nine": "Same nine, order-independent benchmark",
              "model1": "Model 1, one year", "model2": "Model 2, one year", "model3": "Model 3, one year",
              "pooled": "Model 3, two years, pooled stealing", "primary": "Frozen 1.0, two years, individual attempts",
              "situational": "Situational-batting alternative"}
    rows = []
    for key, label in labels.items():
        rmse = np.sqrt(np.mean((field[key] - field.runs) ** 2))
        rows.append([label, f"{field[key].mean():.4f}", f"{rmse:.4f}"])
    tab(out, "4_1", ["Specification", "Mean estimate", "RMSE"], rows)

def model_figures(out):
    fixed = frame(DATA / "model" / "fixed_nine.csv")
    fig,(ax,bx) = plt.subplots(1,2,figsize=(7.45,3.22),gridspec_kw={"width_ratios":[1.14,1]},layout="constrained")
    limits = [fixed[["common_br","mean_9"]].min().min()-.05, fixed[["common_br","mean_9"]].max().max()+.05]
    ax.plot(limits, limits, ls="--",color="#746f68",lw=1,label="Equal estimates")
    ax.scatter(fixed.common_br, fixed.mean_9,s=13,color=GREEN,alpha=.55,lw=0)
    ax.set(xlim=limits,ylim=limits,xlabel="BaseRuns per nine innings",ylabel="Model 1.0 runs per nine innings",aspect="equal")
    ax.legend(frameon=False,fontsize=8,loc="lower right")
    panel(ax,"A  Fixed-nine scoring estimates")
    diff = fixed.mean_9-fixed.common_br
    bx.hist(diff,bins=np.arange(-.201,.008,.01),color=GREEN,rwidth=.93)
    bx.axvline(0,color="#746f68",ls="--",lw=1)
    bx.axvline(diff.mean(),color=RUST,lw=1.5)
    bx.text(.85,.89,f"Mean difference\n{diff.mean():+.3f} runs",ha="right",va="top",transform=bx.transAxes,color=RUST)
    bx.set(xlabel="Model 1.0 minus BaseRuns (runs per nine)",ylabel="Number of starting lineups",xlim=(-.205,.015))
    panel(bx,"B  Difference between estimates")
    save(fig,out,"4_1")
    pos = frame(DATA / "lineups" / "positional.csv")
    fig,axes = plt.subplots(5,2,figsize=(7.35,6.45),sharex=True,layout="constrained")
    for i,(key,label) in enumerate(CONTRASTS.items()):
        p = pos[pos.contrast==key].sort_values("slot")
        for j,field in enumerate(["gain_162","gain_per100_turns"]):
            ax = axes[i,j]
            y = p[field]
            pad=(y.max()-y.min())*.25
            ax.plot(p.slot,y,"o-",color=GREEN,lw=1.4,ms=3.8)
            ax.scatter(p.loc[y.idxmax(),"slot"],y.max(),color=RUST,edgecolor="white",lw=.6,zorder=3)
            ax.set(xlim=(.68,9.32),ylim=(y.min()-pad,y.max()+pad),xticks=range(1,10))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.grid(axis="y",color=GRID,lw=.45)
            ax.tick_params(labelsize=7)
            if i==0: ax.set_title(["Gain per 162 complete games","Gain per 100 baseline batting turns"][j],fontsize=10)
            if i==4: ax.set_xlabel("Batting position")
            if j==0: ax.set_ylabel(label,rotation=0,ha="right",va="center",fontsize=8)
    save(fig,out,"5_1")
    rows=[]
    for key in [*list(CONTRASTS)[:4],"hits_speed_only","speed_plus_group_attempts"]:
        p=pos[pos.contrast==key]
        g=p.loc[p.gain_162.idxmax()]
        h=p.loc[p.gain_per100_turns.idxmax()]
        label = {"balanced_obp": "Balanced modeled OBP, +.010", "hr_for_single": "Home run for single, .010",
                 "double_for_single": "Double for single, .010", "other_nonhit_for_k": "Other eligible nonhit for strikeout, .010",
                 "hits_speed_only": "Speed Q3 to Q5, Q3 steal activity fixed",
                 "speed_plus_group_attempts": "Speed Q3 to Q5, group-linked activity"}[key]
        rows.append([label,int(g.slot),f"{g.gain_162:.3f}",int(h.slot),f"{h.gain_per100_turns:.4f}"])
    tab(out,"5_1",["Improvement","Slot (162 games)","Gain (162 games)","Slot (100 turns)","Gain (100 turns)"],rows)

def optimization(out):
    d=DATA/"lineups"
    computed=ROOT/"results"/"lineups"
    exposures=frame(d/"case_exposures.csv")
    outcomes=frame(computed/"decision_results.csv").query("method=='point_optimum'")
    fig,ax=plt.subplots(figsize=(6.2,2.6),layout="constrained")
    for (team,label), mark,color in zip(CASES.items(),["o","s","^"],[GREEN,RUST,"#4e6588"]):
        g=exposures[exposures.team==team].sort_values("slot")
        ax.plot(g.slot,g.penalty_162,marker=mark,c=color,label=f"{g.name.iloc[0]} ({team})",lw=1.5,ms=4)
    ax.axhline(1,c="#666",ls=":",lw=.8)
    ax.set(xticks=range(1,10),xlabel="Required batting position",ylabel="Cost in expected runs / 162 games")
    ax.legend(frameon=False,fontsize=8,loc="upper left")
    save(fig,out,"6_1")
    fig,ax=plt.subplots(figsize=(6.15,2.05),layout="constrained")
    for y,key in enumerate(["prob_positive","prob_within_one","prob_wins"]):
        vals=outcomes[key]
        ax.scatter(vals,y+np.linspace(-.13,.13,len(vals)),s=10,color="#a3b9b0",lw=0)
        ax.scatter(vals.mean(),y,marker="D",s=33,color=GREEN,zorder=3)
        ax.text(1.03,y,f"{100*vals.mean():.1f}%",va="center")
    ax.set(yticks=range(3),yticklabels=["Outscores documented order","Within one run of best found","Ties for best found"],
           ylim=(2.4,-.4),xlim=(-.02,1.16),xticks=np.arange(0,1.01,.25),xlabel="Share of paired hitter-projection draws")
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    save(fig,out,"6_2")
    opened=frame(d/"opening.csv").set_index("team")
    decisions=frame(computed/"team_decisions.csv").set_index("team")
    rows=[]; choices=[]
    for team,name in CASES.items():
        r=opened.loc[team]; z=decisions.loc[team]
        rows.append([name,*[f"{r[k]:.3f}" for k in ["worst_9","mean_9","actual_9","best_9"]],int(r.within_one_count)])
        choices.append([name,f"{z.median_gain_162:+.2f}",f"{z.gain_lo95:+.2f}",f"{z.gain_hi95:+.2f}",f"{100*z.prob_positive:.1f}%"])
    tab(out,"6_1",["Roster","Worst","Mean","Documented","Best","Within one"],rows)
    tab(out,"6_3",["Roster","Median gain","Lower 95%","Upper 95%","Positive draws"],choices)
    s=frame(computed/"strategy_summary.csv").query("cohort=='later'").set_index("strategy")
    rows=[]
    for key in ["documented","obp","hr","quality","conventional","neutral_assignment","local_swaps","exhaustive"]:
        r=s.loc[key]
        label = {"documented": "Documented order", "obp": "Highest OBP first", "hr": "Highest home-run rate first",
                 "quality": "Highest overall quality first", "conventional": "Conventional roles",
                 "neutral_assignment": "Neutral-teammate assignment", "local_swaps": "Successive swaps",
                 "exhaustive": "Exhaustive maximum"}[key]
        rows.append([label,f"{r.gain_mean_162:+.2f}",f"{r.loss_mean_162:.2f}",f"{int(r.within_100)}/150"])
    tab(out,"6_2",["Strategy","Mean gain","Mean gap","Within one run"],rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-data",type=Path,help="Locally reconstructed 90-row team-season input for Figure 3.1.")
    parser.add_argument("--historical-dir", type=Path, default=DATA/"historical",
                        help="Directory for the rebuilt historical plotting aggregates.")
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"exhibits")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    configure()
    history(args.output,args.team_data,args.historical_dir)
    model_figures(args.output)
    optimization(args.output)
    field_table(args.output)
    tab(args.output, "B_1", ["Comparison", "Observational or experimental unit"], [
        ['Historical opportunity', 'One existing baserunner followed to the end of his opportunity, or one appearance of a runner at the start of a specified hit. The latter measures scoring on that hit.'],
        ['Historical team strength', 'One of 90 team-seasons, using actual games played. Published in-season batting and scoring statistics describe the same season.'],
        ['Pregame scoring check', 'One team side completing eight offensive innings. Observed and projected scoring share that horizon. The repeated-nine comparison contrasts means for two orders of exactly the same starters.'],
        ['Positional intervention', "One change to one hitter's outcome probabilities or running profile. Expected team runs per 100 turns use baseline turns at the affected slot."],
        ['Fixed-nine order', 'One named arrangement of a roster. All 9! arrangements have the same inputs. Multiplication by 162 repeats the complete-nine-inning difference on a common scale.'],
        ['Projection sensitivity', "A paired draw of the hitters' batting probabilities. Each alternative receives the same nine player vectors within the draw. Intervals summarize the conditional spread of expected scores."],
    ])
    print(f"Seven figures and seven tables written to {args.output.name}/")
    print("Figure 3.1:", "reconstructed from local provider inputs" if args.team_data else "printed paper exhibit (licensed inputs required to regenerate)")
    print("Table B.1 is a study-design table.")

if __name__=="__main__":
    main()
