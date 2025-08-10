import pandas as pd
from collections import defaultdict
from nbs_basemodel import NbSModel


def main(steps=120, output_file="results_long.csv"):
    # Instantiate the model with spatial mesh and CT data
    model = NbSModel(
        grid_path='../data/grid_capetown.csv',
        ct_path='../data/ctdata.csv',
        rent_delay_ticks=6,
        n_prospectives=2000
    )
    model.displacement_log = []

    # Smoke-test: print initial counts and a sample household
    print("Patches:     ", len(model.patches))
    print("Households:  ", len(model.households))
    print("Prospectives:", len(model.prospectives))
    if model.households:
        hh = model.households[0]
        print(
            "Sample HH:",
            "pos=", hh.pos,
            "race=", hh.race,
            f"income={hh.income:.2f}",
            f"rent={hh.rent:.2f}",
            "ward=", hh.ward_id
        )

    # Prepare storage for per-ward, per-tick records
    records = []

    # Run the model and collect per-ward aggregates each tick
    for tick in range(steps):
        model.step()
        if tick % 10 == 0:
            print(f"step {tick}: Vacancies={model.vacancy_count}")

        # group households by ward
        ward_groups = defaultdict(list)
        for hh in model.households:
            ward_groups[hh.ward_id].append(hh)

        # for each ward, compute metrics at this tick
        for ward, hhs in ward_groups.items():
            nonvac_hhs = [h for h in hhs if not h.vacant]
            if nonvac_hhs:
                model.wards[ward].average_rent = sum(h.rent for h in nonvac_hhs) / len(nonvac_hhs)
            else:
                model.wards[ward].average_rent = 0.0

            liv_score = model.liveability_score
            vac_count = sum(1 for h in hhs if h.vacant)
            # count move-outs and move-ins at this tick for this ward
            current_step = tick + 1  # because NbSModel.step() increments step_count at the end
            outs = sum(
                1
                for e in model.displacement_log
                if e['step'] == current_step and e['event'] == 'move_out' and e['ward'] == ward
            )
            ins = sum(
                1
                for e in model.displacement_log
                if e['step'] == current_step and e['event'] == 'move_in' and e['ward'] == ward
            )

            records.append({
                'tick': tick,
                'ward': ward,
                'Average_Rent': model.wards[ward].average_rent,
                'Liveability_Score': liv_score,
                'Vacancy_Count': vac_count,
                'Move_Out_Count': outs,
                'Move_In_Count': ins
            })

    # Save the long‐form per-ward results
    pd.DataFrame(records).to_csv(output_file, index=False)
    print(f"Per-ward results saved to {output_file}")

    global_df = model.datacollector.get_model_vars_dataframe()
    global_df.to_csv("results_global.csv")
    print("Global results saved to results_global.csv")

    # Dump the detailed move-in/move-out log
    pd.DataFrame(model.displacement_log).to_csv("displacement_log.csv", index=False)
    print("Displacement log saved to displacement_log.csv")

    # final occupied household demographics
    final_hh = pd.DataFrame([
        {'ward_id': h.ward_id, 'race': h.race}
        for h in model.households if not h.vacant
    ])
    final_props = (
        final_hh
        .groupby('ward_id')['race']
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .reset_index()
    )
    final_props.to_csv('final_household_demographics.csv', index=False)
    print("Exported final_household_demographics.csv")


if __name__ == "__main__":
    main()
