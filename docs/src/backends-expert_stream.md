# `src/backends/expert_stream.hpp` - the expert tier's reads ahead

Members of `ExpertTier` ([expert tier](backends-expert_tier.md)), which `expert_tier.hpp` declares and includes after the class.
They follow where each held pass is and when it comes to each layer (`reach`, `timed`, `land`, `shut`, `distances`), start the prompt's stream's reads and the forecasts' (`stream_next`, `read_ahead`, `part`), and find the frames for them (`room_held`, `room_streamed`).
The stream's loop, `stream`, stays in the class.
How they work together is on the class's page ([expert tier](backends-expert_tier.md), Held layers and Prompt passes).
