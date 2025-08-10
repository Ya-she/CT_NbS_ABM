from mesa import Model, Agent
from mesa.space import MultiGrid
from mesa.datacollection import DataCollector
from mesa.time import RandomActivation
import math
import numpy as np
from statistics import mean
from data_processing import prepare_capetown_grid
from numba import jit
import pandas as pd
import random
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r"(?s).*place_agent.*"
)



def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class PatchAgent(Agent):
    def __init__(self, unique_id, model, pos):
        super().__init__(unique_id, model)
        self.ward_id = None
        self.pos = pos
        self.NbS_percentage = random.random()
        self.pollution_index = random.randint(0, 9)
        self.distance_to_green = random.randint(0, 49)
        self.heat_level = random.randint(0, 9)
        self.NbS_implemented = False
        self.community_garden = False
        self.rent_update_delay = False
        self.rent_updated = False
        self.NbS_tick = 0
        self.initial_households = 0
        self.livability = 0
        self.unique_id = unique_id
        self.model = model

    def step(self):
        # update patch-specific properties here
        if self.NbS_implemented:
            self.pollution_index *= 0.7
            self.heat_level *= 0.7
        else:
            self.pollution_index *= 0.98
            self.heat_level *= 0.98


class HouseholdAgent(Agent):
    def __init__(self, unique_id, model, pos,
                 neighborhood, income, rent, race):
        super().__init__(unique_id, model)

        self.pos = pos
        self.unique_id = unique_id
        self.model = model
        self.neighborhood_type = neighborhood
        self.income = income
        self.rent = rent
        self.race = race
        self.ward_id = None
        self.vacant = False
        self.origin = "local"
        self.vacant_since = None
        self.size = getattr(self, 'size', 1)
        self.vacant_duration = 0

    def step(self):
        # update the vacant_duration counter
        if self.vacant:
            self.vacant_duration += 1
        else:
            self.vacant_duration = 0
        # each tick, households will move out
        self.move_out()

    def move_out(self):
        """
        Probabilistically mark a household vacant, stamp the step when
        it went vacant, and apply long-vacancy rent discounts.
        """
        if not self.vacant:
            # 1) compute affordability ratio
            ratio = self.rent / self.income if self.income > 0 else 0
            ward_id = self.ward_id

            # 2) lookup eviction parameters
            params = self.model.eviction_params.get(
                ward_id,
                self.model.default_eviction
            )
            slope = params['slope']
            scale = params['scale']

            # 3) use the tunable threshold
            thr = self.model.eviction_threshold
            risk = 1 / (1 + math.exp(-slope * (ratio - thr)))

            # 4) apply eviction draw
            if random.random() < risk * scale:
                self.vacant = True
                self.vacant_since = self.model.step_count
                self.model.move_out_count += 1
                self.model.move_out_count_by_ward[self.ward_id] += 1
                self.model.displacement_log.append({
                    'event': 'move_out',
                    'ward': self.ward_id,
                    'race': self.race,
                    'ratio': ratio,
                    'income': self.income,
                    'step': self.model.step_count,
                    'pos_x': self.pos[0],
                    'pos_y': self.pos[1]
                })

        else:
            # 5) long-vacancy discount after 12 ticks
            vacancy_duration = self.model.step_count - self.vacant_since
            if vacancy_duration > 12 and random.random() < 0.10:
                self.rent *= 0.98


class Ward:
    def __init__(self, ward_id, patches, households):
        self.id = ward_id
        self.patches = patches
        self.households = households
        self.average_rent = 0.0
        self.nbS_coverage = 0.0
        self.update_stats()

    def update_stats(self):
        # computing avg rent of non-vacant houses in this ward
        rents = [h.rent for h in self.households if not h.vacant]
        self.average_rent = mean(rents) if rents else 0.0
        # Compute fraction of patches with NbS implemented
        total_patches = len(self.patches)
        self.nbS_coverage = (sum(1 for p in self.patches if p.NbS_implemented)
                             / total_patches) if total_patches else 0.0

    def cap_rent_drop(self, cap_fraction=0.2):
        """
        Ensure that no household rent drops below 'cap_fraction' of its income.
        Example policy to prevent rents falling too low.
        """
        for h in self.households:
            min_rent = cap_fraction * h.income
            if h.rent < min_rent:
                h.rent = min_rent

    def trigger_NbS(self, model, coverage_threshold=0.1):
        """
        If NbS coverage is below threshold, trigger NbS on additional patches.
        Example: implement NbS on 10% of remaining patches.
        """
        if self.nbS_coverage < coverage_threshold:
            candidates = [p for p in self.patches if not p.NbS_implemented]
            num_to_add = max(1, int(0.1 * len(self.patches)))
            for patch in random.sample(candidates, min(len(candidates), num_to_add)):
                patch.NbS_implemented = True
                patch.NbS_tick = model.schedule_time


class Market:
    def __init__(self, initial_rates, annual_inflation=0.05):
        """
        initial_rates: dict mapping ward_id -> initial rent_per_sqm
        annual_inflation: float, e.g. 0.05 for 5% per year
        """
        # store it so other methods can reference it
        self.annual_inflation_rate = annual_inflation

        # compute the per-month (or per time-step) factor
        self.monthly_factor = (1 + self.annual_inflation_rate) ** (1 / 12)

        # copy initial rents
        self.rent_per_m2 = initial_rates.copy()
        self.history = []

    def update(self):
        """
        Apply inflation to each ward's rent_per_m2 for one time-step.
        """
        for ward, rate in self.rent_per_m2.items():
            self.rent_per_m2[ward] = rate * self.monthly_factor
        # record a snapshot
        self.history.append(self.rent_per_m2.copy())

    def shock(self, shock_factors):
        """
        Apply an exogenous shock: shock_factors is a dict ward_id -> multiplier.
        """
        for ward, factor in shock_factors.items():
            if ward in self.rent_per_m2:
                self.rent_per_m2[ward] *= factor


class ProspectiveMover(Agent):
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        self.ward_id = None
        self.unique_id = unique_id
        self.model = model
        self.income = random.randint(2000, 7000)
        self.race = random.choice(["White", "Coloured"])
        self.preferred_type = random.choice(["high", "low"])
        self.vacant = False
        self.origin = "external"
        self.pos = None

    def step(self):
        # prospective movers do nothing
        pass


class NbSModel(Model):
    def __init__(self,
                 grid_path: str,
                 ct_path: str,
                 rent_delay_ticks: int = 4,
                 n_prospectives: int = None,
                 eviction_threshold: float = 0.30,
                 movein_threshold: float = 0.30
                 ):
        super().__init__()

        self.schedule = RandomActivation(self)
        self.schedule_time = 0
        self.step_count: int = 0

        # Configurable parameters
        self.rent_delay_ticks = rent_delay_ticks
        self.base_prospectives = n_prospectives
        self.current_prospectives = n_prospectives
        self.eviction_threshold = eviction_threshold
        self.movein_threshold = movein_threshold

        # Initialize stats & containers
        self.patches = []
        self.households = []
        self.prospectives = []
        self.displacement_log: list[dict] = []

        self.NbS_rollout_step = 0
        self.move_out_count: int = 0
        self.move_in_count = 0

        self.average_rent = 0.0
        self.vacancy_count = 0

        self.liveability_score = 0.0
        self.liveability_history = []

        # Load & prepare the spatial mesh
        mesh_df, width, height = prepare_capetown_grid(grid_path, ct_path)
        self.mesh_df = mesh_df
        self.width = width
        self.height = height
        self.grid = MultiGrid(self.width, self.height, torus=False)
        cells_per_ward = mesh_df['ward_id'].value_counts().to_dict()

        # Place PatchAgents
        self.patches = []
        uid = 0
        for _, row in mesh_df.iterrows():
            pos = (int(row['x_idx']), int(row['y_idx']))
            patch = PatchAgent(uid, self, pos)
            patch.ward_id = row['ward_id']
            patch.pct_black = row['black_african']
            patch.pct_coloured = row['coloured']
            patch.pct_white = row['white']
            patch.pct_other = row['other']
            patch.pct_asian = row['asian']
            self.grid.place_agent(patch, pos)
            self.patches.append(patch)
            self.schedule.add(patch)
            uid += 1

        pilot = sorted(self.patches,
                       key=lambda p: p.NbS_percentage,
                       reverse=True)
        n_pilot = max(1, int(0.05 * len(self.patches)))
        for p in pilot[:n_pilot]:
            p.NbS_implemented = True
            p.NbS_tick = 0
            p.rent_update_delay = False

        self.to_pilot = [p for p in self.patches if p not in pilot[:n_pilot]]
        random.shuffle(self.to_pilot)

        # How many new patches to enable each time pilot_scale_up() runs
        self.pilot_chunk_size = 8

        # Initialisaing a Market to hold rent-per-sqm for each ward, with inflation dynamics, beginning at 1% pm

        median_inc_by_ward = mesh_df.groupby('ward_id')['median_income'].median()
        initial_rates = {ward: median_inc_by_ward[ward] / 10.0 for ward in median_inc_by_ward.index}
        self.market = Market(initial_rates, annual_inflation=0.05)  # e.g., 1% monthly inflation

        # Also create a dictionary to store PatchAgent lists by ward
        from collections import defaultdict
        self.patches_by_ward = defaultdict(list)
        for patch in self.patches:
            self.patches_by_ward[patch.ward_id].append(patch)

        self.carrying_cap_per_ward = {
            57: 3500,  # Observatory: high-income ward
            79: 1200,  # Mitchell's Plain: low-income ward
        }
        # assign default for other wards based on median income
        default_cap = mesh_df.groupby("ward_id")["median_income"].median() / 2.5
        for ward in default_cap.index:
            if ward not in self.carrying_cap_per_ward:
                self.carrying_cap_per_ward[ward] = default_cap[ward]

        # Compute households per cell from CT data
        # cells_per_ward: how many mesh cells in each ward
        cells_per_ward = mesh_df.groupby('ward_id').size()
        # hh_per_ward: total households per ward from ctdata
        hh_per_ward = (mesh_df.drop_duplicates('ward_id')
            .set_index('ward_id')['households'])
        # evenly split across cells (round to integer)
        hh_per_cell = (hh_per_ward / cells_per_ward).round().astype(int)

        # Place exactly hh_per_cell agents in each mesh cell
        self.INCOME_COLUMN = {
            'Black': 'black_african_income',
            'Coloured': 'coloured_income',
            'Other': 'other_income',
            'Asian': 'asian_income',
            'White': 'white_income'
        }

        race_cols = {
            "Black": "black_african_income",
            "Coloured": "coloured_income",
            "White": "white_income",
            "Asian": "asian_income",
            "Other": "other_income",
        }
        self.race_income_by_ward: dict[int, dict[str, float]] = {}

        for ward_id, ward_df in mesh_df.groupby("ward_id"):
            self.race_income_by_ward[ward_id] = {
                race: float(ward_df[col].median())
                for race, col in race_cols.items()
            }

        self.households = []
        for _, row in mesh_df.iterrows():
            ward = row['ward_id']
            n_hhs = hh_per_cell.loc[ward]
            x, y = int(row['x_idx']), int(row['y_idx'])
            # generate households for this patch
            new_households = self._generate_households(n_hhs, ward, row, uid, x, y)
            # place households in the grid and model
            for agent in new_households:
                self.grid.place_agent(agent, (x, y))
                self.households.append(agent)
                self.schedule.add(agent)
            # after placing agents, update the patch's initial household count
            cell_agents = self.grid.get_cell_list_contents((x, y))
            patch = next(a for a in cell_agents if isinstance(a, PatchAgent))
            patch.initial_households = n_hhs

            uid += n_hhs
        self.households_by_patch = defaultdict(list)
        for h in self.households:
            if not getattr(h, "vacant", False):
                self.households_by_patch[h.pos].append(h)

        if self.base_prospectives is None:
            # choose 1/3 of households as the pool size
            fallback = max(1, len(self.households) // 3)
            self.base_prospectives = fallback

        self.n_prospectives = self.base_prospectives
        self.current_prospectives = self.base_prospectives

        # Build ward‐level counts and map patches by ward
        from collections import Counter, defaultdict

        ward_counts = Counter(hh.ward_id for hh in self.households)
        wards = list(ward_counts.keys())
        ward_weights = [ward_counts[w] for w in wards]
        total_hhs = sum(ward_weights)
        ward_probs = [wc / total_hhs for wc in ward_weights]

        self.patches_by_ward = defaultdict(list)
        for p in self.patches:
            self.patches_by_ward[p.ward_id].append(p)

        self.wards = {}
        for ward_id, patch_list in self.patches_by_ward.items():
            hh_list = [h for h in self.households if h.ward_id == ward_id]
            self.wards[ward_id] = Ward(ward_id, patch_list, hh_list)

        self.move_out_count_by_ward = Counter()
        self.move_in_count_by_ward = Counter()
        # Ward-specific eviction risk: (slope, scale)
        self.eviction_params = {
            57: {'slope': 8.0, 'scale': 0.3},
            79: {'slope': 6.0, 'scale': 0.25},
        }

        self.default_eviction = {'slope': 3.5, 'scale': 0.45}

        # vacancy parameters by ward:
        self.vacancy_params_by_ward = {
            57: {
                'LOW': 0.05, 'HIGH': 0.10,
                'MAX_LOW': 0.00035, 'MAX_HIGH': 0.00095
            },
            79: {
                'LOW': 0.05, 'HIGH': 0.10,
                'MAX_LOW': 0.007, 'MAX_HIGH': 0.019
            }
        }

        self.vacancy_penalty_by_ward = {ward: 0.0 for ward in self.vacancy_params_by_ward}

        # rent cuts by wards
        self.vacancy_duration_rules = {
            57: {'cut_months': 3, 'cut_pct': 0.02,
                 'rebid_months': 6, 'rebid_pct': 0.01},
            79: {'cut_months': 3, 'cut_pct': 0.04,
                 'rebid_months': 6, 'rebid_pct': 0.02},
        }

        # household income growth parameters
        self.annual_income_growth = 0.005
        # Convert that to a monthly multiplier
        self.monthly_income_factor = (1 + self.annual_income_growth) ** (1 / 12)

        # fallback defaults for any other ward
        self.default_vac_params = {'LOW': 0.05, 'HIGH': 0.10, 'MAX_LOW': 0.002, 'MAX_HIGH': 0.008}

        # Sample the prospective movers reflecting ward & race distributions
        self.prospectives = []
        for _ in range(self.n_prospectives):
            # a) choose a ward
            ward = random.choices(wards, weights=ward_probs, k=1)[0]
            # b) choose a random patch in that ward
            init_patch = random.choice(self.patches_by_ward[ward])
            # c) sample race from that patch’s CT proportions
            races = ["Black", "Coloured", "White", "Other", "Asian"]
            probs = [
                init_patch.pct_black,
                init_patch.pct_coloured,
                init_patch.pct_white,
                init_patch.pct_other,
                init_patch.pct_asian
            ]
            race = random.choices(races, weights=probs, k=1)[0]

            # d) instantiate, place, schedule, record
            mover = ProspectiveMover(uid, self)
            mover.race = race
            mover.ward_id = ward
            self.grid.place_agent(mover, init_patch.pos)
            self.schedule.add(mover)
            self.prospectives.append(mover)
            uid += 1

        self.average_rent = np.mean([h.rent for h in self.households])
        self.vacancy_count = sum(h.vacant for h in self.households)

        model_reporters = {
            "Average_Rent": lambda m: m.average_rent,
            "Move_Out_Count": lambda m: m.move_out_count,
            "Move_In_Count": lambda m: m.move_in_count,
            "Vacancy_Count": lambda m: m.vacancy_count,
            "Vacancy_Rate_High": lambda m: (
                    sum(1 for h in m.households
                        if h.neighborhood_type == "high" and h.vacant)
                    / max(1, sum(1 for h in m.households
                                 if h.neighborhood_type == "high"))
            ),
            "Vacancy_Rate_Low": lambda m: (
                    sum(1 for h in m.households
                        if h.neighborhood_type == "low" and h.vacant)
                    / max(1, sum(1 for h in m.households
                                 if h.neighborhood_type == "low"))
            ),
            "Liveability_Score": lambda m: m.liveability_score,
        }

        for wid in self.wards:
            model_reporters[f"Average_Rent_Ward_{wid}"] = (
                lambda m, w=wid: m.wards[w].average_rent
            )
            model_reporters[f"Move_Out_Ward_{wid}"] = (
                lambda m, w=wid: m.move_out_count_by_ward.get(w, 0)
            )
            model_reporters[f"Move_In_Ward_{wid}"] = (
                lambda m, w=wid: m.move_in_count_by_ward.get(w, 0)
            )
            model_reporters[f"Vacancies_Ward_{wid}"] = (
                lambda m, w=wid: sum(
                    1 for hh in m.households
                    if hh.ward_id == w and hh.vacant
                )
            )
        self.datacollector = DataCollector(model_reporters=model_reporters)
        print("Reporting columns:", list(self.datacollector.model_reporters.keys()))

    def _generate_households(self, n_hhs: int, ward: int, row: pd.Series, uid_start: int, x: int, y: int):
        """Helper method to create multiple HouseholdAgents in bulk, now passing race into __init__."""
        # Build the race‐choice array from  CT proportions
        races = ["Black", "Coloured", "White", "Other", "Asian"]
        race_probs = np.array([
            row['black_african'],
            row['coloured'],
            row['white'],
            row['other'],
            row['asian']
        ])
        race_probs = race_probs / race_probs.sum()
        race_choices = np.random.choice(races, size=n_hhs, p=race_probs)

        #  Draw incomes per race
        incomes = []
        for race in race_choices:
            col = self.INCOME_COLUMN[race]
            mean_inc = row[col]
            income = max(0, np.random.normal(mean_inc, 0.2 * mean_inc))
            incomes.append(income)

        # Compute household size and rent per ward, then create agents
        households = []
        for i, race in enumerate(race_choices):
            income = incomes[i]
            # Determine neighborhood type
            neighborhood = 'high' if income > row['median_income'] else 'low'

            # Sample household size based on ward (example distributions)
            if ward == 57:
                # Ward 57: low-density, high-income (smaller households)
                size = random.choices([1, 2, 3, 4], weights=[0.2, 0.4, 0.3, 0.1])[0]
            elif ward == 79:
                # Ward 79: high-density, low-income (larger households)
                size = random.choices([2, 3, 4, 5, 6], weights=[0.1, 0.2, 0.4, 0.2, 0.1])[0]
            else:
                # Other wards: generic fallback
                size = random.choice([1, 2, 3, 4, 5])

            # Compute rent using the ward's current market rate
            rent_per_m2 = self.market.rent_per_m2.get(ward, 1.0)
            rent = size * rent_per_m2

            # Instantiate the agent
            agent = HouseholdAgent(
                uid_start + i,
                self,
                (x, y),
                neighborhood,
                income,
                rent,
                race
            )
            agent.ward_id = ward
            agent.size = size  # Store household size explicitly
            households.append(agent)

        return households

    def step(self):
        # After the configured delay, allow NbS patches to start getting their rent bump
        for patch in self.patches:
            if patch.NbS_implemented and not patch.rent_update_delay:
                if (self.schedule_time - patch.NbS_tick) >= self.rent_delay_ticks:
                    patch.rent_update_delay = True

        # reset per-tick counters
        if self.schedule_time > 0 and self.schedule_time % 6 == 0:
            self.pilot_scale_up()

        self.move_in_count = 0
        self.move_out_count = 0

        # reset per ward counters
        self.move_in_count_by_ward.clear()
        self.move_out_count_by_ward.clear()

        print(f"Step {self.step_count} started")

        self.market.update()

        # compound inflation on existing leases
        infl = self.market.monthly_factor  # ≈ 1.004
        for h in self.households:
            if not h.vacant:
                h.rent *= infl

        # monthly household pay rise
        for h in self.households:
            if not h.vacant:
                h.income *= self.monthly_income_factor

        # Batch process patches
        for patch in self.patches:
            patch.rent_updated = False

            # Update pollution & heat in one pass
            if patch.NbS_implemented:
                patch.pollution_index *= 0.7
                patch.heat_level *= 0.7
            else:
                patch.pollution_index *= 0.98
                patch.heat_level *= 0.98

        # Use scheduler for agent steps
        for agent in random.sample(self.schedule.agents, k=min(5000, len(self.schedule.agents))):
            agent.step()
        print("Schedule stepped")

        self.adjust_rent_by_vacant_duration()

        # Batch rent adjustments
        self.calculate_increase()
        self.move_in()
        self.adjust_rent_based_on_vacancy()

        # Liveability scoring
        self.evaluate_effectiveness()
        self.liveability_history.append(self.liveability_score)

        for patch in self.patches:
            # Count non-vacant households in this patch
            agents = self.grid.get_cell_list_contents(patch.pos)
            occupied = sum(1 for a in agents
                           if isinstance(a, HouseholdAgent) and not a.vacant)
            # Occupancy ratio
            occ_ratio = (occupied / patch.initial_households) if patch.initial_households > 0 else 0
            # Environmental penalty (higher pollution/heat reduces livability)
            env_score = max(0, 100 - (5 * patch.pollution_index + 3 * patch.heat_level))
            # NbS bonus
            nbs_score = 20 if patch.NbS_implemented else 0
            # Combine into a livability score
            patch.livability = env_score * 0.5 + nbs_score + occ_ratio * 10

        for ward in self.wards.values():
            ward.update_stats()
            ward.cap_rent_drop(cap_fraction=0.2)
            ward.trigger_NbS(self, coverage_threshold=0.1)

        rents = [h.rent for h in self.households if not h.vacant]
        self.average_rent = mean(rents) if rents else 0.0

        self.vacancy_count = sum(1 for h in self.households if h.vacant)
        self.datacollector.collect(self)

        self.schedule_time += 1
        self.step_count += 1

    def implement_NbS(self):
        """
        Pilot-to-scale: green ~1 % of remaining ungreened patches per month
        (≈10 % per year) until all patches upgraded.
        """
        ung = [p for p in self.patches if not p.NbS_implemented]
        if not ung:
            return

        quota = max(1, int(0.01 * len(self.patches)))
        to_sample = min(quota, len(ung))
        for patch in random.sample(ung, to_sample):
            patch.NbS_implemented = True
            patch.NbS_tick = self.schedule_time
            patch.rent_update_delay = False

    def pilot_scale_up(self):
        # Turn on only pilot_chunk_size more patches each call
        for _ in range(min(self.pilot_chunk_size, len(self.to_pilot))):
            patch = self.to_pilot.pop(0)
            patch.NbS_implemented = True
            patch.NbS_tick = self.schedule_time
            # no more rent_update_delay gating

    def calculate_increase(self):
        """
        Apply logistic rent growth on implemented NbS patches and
        a lighter spatial spillover to neighboring patches.
        """
        alpha = 0.03
        for patch in self.patches:
            if not patch.NbS_implemented:
                continue

            # How long it’s been since this patch went live:
            age = self.schedule_time - patch.NbS_tick
            # Ramp from 0 (just implemented) to 1 (after rent_delay_ticks)
            ramp = min(age / self.rent_delay_ticks, 1.0)

            cap = self.carrying_cap_per_ward[patch.ward_id]
            # Apply each patch’s bump to its current residents
            for h in self.households_by_patch[patch.pos]:
                growth = h.rent * alpha * ramp * (1 - h.rent / cap)
                h.rent += growth

                # Spillover to Nearby Patches
                neighbors = self.grid.get_neighbors(
                    patch.pos, moore=True, include_center=False, radius=8
                )

                # ward-specific spillover parameters
                spill_params = {
                    79: {'alpha': 0.10, 'gamma': 0.05},
                    57: {'alpha': 0.03, 'gamma': 0.20},
                }
                params = spill_params.get(patch.ward_id, {'alpha': 0.05, 'gamma': 0.10})
                alpha, gamma = params['alpha'], params['gamma']

                for nbr in neighbors:
                    if isinstance(nbr, PatchAgent):
                        dist = euclidean(nbr.pos, patch.pos)
                        # the classic spillover formula
                        spill = alpha * (1 - math.exp(-gamma * dist))
                        # cap at +20%
                        cap = min(spill, 0.20)
                        for agent in self.grid.get_cell_list_contents(nbr.pos):
                            if isinstance(agent, HouseholdAgent) and not agent.vacant:
                                agent.rent += agent.rent * cap

                # Mark Patch as Updated
                patch.rent_updated = True

    def move_in(self):
        """
        Fill vacant houses with external movers based on vacancy pressure,
        liveability scaling, and a simple utility function over NbS and environment.
        """
        # 1. Refresh the pool of prospective movers
        self.refresh_prospective_movers()

        # 2. Identify all patches with at least one vacant HouseholdAgent
        vacant_cells = [
            p for p in self.patches
            if any(isinstance(a, HouseholdAgent) and a.vacant
                   for a in self.grid.get_cell_list_contents(p.pos))
        ]

        if not vacant_cells or not self.prospectives:
            return

        # 3. Precompute utility scores in one pass
        utils = []
        for p in vacant_cells:
            nbs_score = p.NbS_percentage * 0.5
            env_score = (10 - p.pollution_index) * 0.2 + (10 - p.heat_level) * 0.2
            type_score = 0.1 if any(
                isinstance(a, HouseholdAgent) and a.neighborhood_type == "high"
                for a in self.grid.get_cell_list_contents(p.pos)
            ) else 0
            utils.append(nbs_score + env_score + type_score)

        # 4. Normalize utilities
        max_util = max(utils) if utils else 1
        norm_utils = [u / max_util for u in utils]

        # 5. Determine mover capacity
        base_capacity = int(self.vacancy_count * 0.25)
        liv_scale = 1 + (self.liveability_score - 50) / 50
        pressure = min(2.0, (self.vacancy_count / len(self.households)) * 2)
        final_capacity = min(
            len(self.prospectives),
            int(base_capacity * liv_scale * pressure)
        )

        # 6. Process movers in bulk
        successful_moves = 0
        attempts = 0
        max_attempts = len(self.prospectives)

        while successful_moves < final_capacity \
                and self.prospectives \
                and attempts < max_attempts:

            mover = self.prospectives.pop(0)
            patch = random.choices(vacant_cells, weights=norm_utils, k=1)[0]

            # Find a vacant HouseholdAgent in that patch
            cell_agents = self.grid.get_cell_list_contents(patch.pos)
            vacant_h = next(
                (a for a in cell_agents if isinstance(a, HouseholdAgent) and a.vacant),
                None
            )

            if not vacant_h:
                attempts += 1
                continue

            # fetch the one-time vacancy penalty for this ward
            penalty = self.vacancy_penalty_by_ward.get(patch.ward_id, 0.0)

            # compute the “full” market rent for this unit
            base_rate = self.market.rent_per_m2.get(patch.ward_id,
                                                    vacant_h.rent / vacant_h.size)
            base_rate = base_rate * vacant_h.size

            # apply exactly one discount
            new_rent = base_rate * (1 - penalty)

            # inclusionary carve-out if you have that flag
            if getattr(vacant_h, "is_inclusionary", False):
                new_rent *= self.inclusionary_discount

            # affordability check: skip if rent > threshold * income
            thr = self.movein_threshold
            if new_rent > thr * mover.income:
                attempts += 1
                continue

            # Create the new occupied HouseholdAgent with the one-shot rent
            new_h = HouseholdAgent(
                mover.unique_id,
                self,
                patch.pos,
                vacant_h.neighborhood_type,
                mover.income,
                new_rent,
                mover.race
            )
            new_h.ward_id = patch.ward_id
            new_h.origin = "external"
            new_h.is_inclusionary = getattr(vacant_h, "is_inclusionary", False)

            # Replace the vacant agent with the new one
            self.grid.remove_agent(vacant_h)
            self.households.remove(vacant_h)
            self.grid.place_agent(new_h, patch.pos)
            self.households.append(new_h)

            # Update counters & log
            self.move_in_count += 1
            self.move_in_count_by_ward[patch.ward_id] += 1
            self.vacancy_count -= 1
            self.displacement_log.append({
                'event': 'move_in',
                'ward': patch.ward_id,
                'race': new_h.race,
                'ratio': new_rent / new_h.income,
                'income': new_h.income,
                'step': self.step_count,
                'pos_x': patch.pos[0],
                'pos_y': patch.pos[1]
            })

            successful_moves += 1
            attempts += 1

    def adjust_rent_based_on_vacancy(self):
        """
        Compute vacancy rates per ward, determine each ward’s vacancy penalty,
        and store it in self.vacancy_penalty_by_ward so that move_in() can apply
        a one-time discount when the unit is re-let. Does NOT adjust h.rent directly.
        """
        # 1. Tally vacancies and group households by ward
        vac_by_ward = {}
        hh_by_ward = {}
        for h in self.households:
            ward = h.ward_id
            hh_by_ward.setdefault(ward, []).append(h)
            if h.vacant:
                vac_by_ward[ward] = vac_by_ward.get(ward, 0) + 1

        # 2. Compute and store the penalty per ward
        for ward, homes in hh_by_ward.items():
            total = len(homes)
            num_vac = vac_by_ward.get(ward, 0)
            vac = (num_vac / total) if total else 0.0

            # Look up this ward’s vacancy parameters (fall back to defaults if missing)
            params = self.vacancy_params_by_ward.get(ward, self.default_vac_params)
            LOW = params['LOW']
            HIGH = params['HIGH']
            MAX_LOW = params['MAX_LOW']
            MAX_HIGH = params['MAX_HIGH']

            # Piecewise‐linear vacancy penalty
            if vac <= LOW:
                vac_penalty = vac * (MAX_LOW / LOW)
            elif vac <= HIGH:
                frac = (vac - LOW) / (HIGH - LOW)
                vac_penalty = MAX_LOW + frac * (MAX_HIGH - MAX_LOW)
            else:
                vac_penalty = MAX_HIGH

            # Store for one-time use in move_in()
            self.vacancy_penalty_by_ward[ward] = vac_penalty


    def evaluate_effectiveness(self):
        """
        Compute a stability‐weighted liveability score combining:
          • environmental quality (pollution & heat),
          • NbS implementation coverage,
          • population stability (1 – vacancy rate).
        """

        # average pollution & heat across all patches
        avg_poll = mean([p.pollution_index for p in self.patches])
        avg_heat = mean([p.heat_level for p in self.patches])

        # environmental subscore (max 50 points)
        env_score = max(0, (100 - (5 * avg_poll + 3 * avg_heat))) * 0.5

        # NbS coverage subscore (max 30 points)
        nbs_score = (sum(1 for p in self.patches if p.NbS_implemented)
                     / len(self.patches)) * 30

        # stability subscore (max 20 points)
        stability = (sum(1 for h in self.households if not h.vacant)
                     / len(self.households))
        stab_score = stability * 20

        # total liveability
        self.liveability_score = env_score + nbs_score + stab_score

    def refresh_prospective_movers(self):
        """
        Adjust the pool of off‐grid prospective movers based on both liveability
        and current vacancy rate. New movers have ward‐ and race‐specific incomes,
        but no assigned position; move_in() will decide their destination.
        """
        # Compute how many movers we want this tick
        vacancy_rate = self.vacancy_count / len(self.households)
        vacancy_factor = 1 + 2 * vacancy_rate
        liv_factor = min(3.0, max(0.5, (self.liveability_score / 50) * vacancy_factor))
        target_movers = int(self.base_prospectives * liv_factor)

        # Build ward‐sampling weights from current household distribution
        ward_counts = Counter(hh.ward_id for hh in self.households)
        wards = list(ward_counts.keys())
        total = sum(ward_counts.values())
        ward_probs = [ward_counts[w] / total for w in wards]

        # Grow the pool if too small
        added = 0
        MAX_NEW = target_movers * 2
        while len(self.prospectives) < target_movers and added < MAX_NEW:
            new_id = max((a.unique_id for a in self.prospectives), default=0) + 1
            mover = ProspectiveMover(new_id, self)

            # Sample a ward for origin (determines income distribution)
            ward = random.choices(wards, weights=ward_probs, k=1)[0]
            mover.ward_id = ward

            # Sample race using ward‐level CT proportions
            demo_patch = random.choice(self.patches_by_ward[ward])
            races = ["Black", "Coloured", "White", "Other", "Asian"]
            probs = [
                demo_patch.pct_black,
                demo_patch.pct_coloured,
                demo_patch.pct_white,
                demo_patch.pct_other,
                demo_patch.pct_asian
            ]
            mover.race = random.choices(races, weights=probs, k=1)[0]

            # Draw income from the ward+race distribution
            mu = self.race_income_by_ward[ward][mover.race]
            mover.income = max(3000, np.random.normal(mu, 0.25 * mu))

            # Leave mover.pos = None; they’ll get placed in move_in()
            self.prospectives.append(mover)
            added += 1

        # Shrink the pool if it overshot
        if len(self.prospectives) > target_movers:
            self.prospectives = self.prospectives[:target_movers]

        # Track pool size
        self.current_prospectives = len(self.prospectives)

    def adjust_rent_by_vacant_duration(self):
        """
        For each HouseholdAgent that’s still vacant, check how many ticks
        it’s been empty (vacant_duration). At exactly cut_months apply
        a one‐off rent cut; at exactly rebid_months apply a one‐off rebid.
        """
        for h in self.households:
            if not h.vacant:
                continue
            rules = self.vacancy_duration_rules.get(h.ward_id)
            if not rules:
                continue
            d = h.vacant_duration

            # one‐off cut at cut_months
            if d == rules['cut_months']:
                h.rent *= (1.0 - rules['cut_pct'])

            # one‐off rebid at rebid_months
            elif d == rules['rebid_months']:
                h.rent *= (1.0 + rules['rebid_pct'])
