# `src/backends/expert_forecast.hpp` - the expert tier's forecasts

Members of `ExpertTier` ([expert tier](backends-expert_tier.md)), which `expert_tier.hpp` declares and includes after the class.
They are the guesses a step takes for its next one (`guess`, `foretell`), the planner thread and its jobs (`plans`, `enqueue`, `plan_told`, `plan_head`), the sources of a forecast (`router`, `predictor`) and the measured share of the names that came true (`calibrate`, `learn`, `share`).
How they work together is on the class's page ([expert tier](backends-expert_tier.md), Forecasts and Guesses).
