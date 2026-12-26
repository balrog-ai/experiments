# HoV Agent (Grok-4.6 + game tools)

**This is an agent score, not a zero-shot model score.** Grok 4.6 plays through tools we wrote for each game. Several of those tools are strong on their own, so the table also shows a fixed script playing with the same tools and no language model.

| Environment | Episodes | With Grok 4.6 | Fixed script, no LLM |
|---|---:|---:|---:|
| BabyAI | 50 | 100.00 ± 0.00 | 12.00 ± 4.60 |
| BabaIsAI | 120 | 99.17 ± 0.83 | 94.17 ± 2.14 |
| TextWorld | 30 | 70.00 ± 8.37 | 69.80 ± 7.78 |
| Crafter | 10 | 75.91 ± 3.64 | 63.64 ± 4.45 |
| MiniHack | 40 | 82.50 ± 6.01 | 87.50 ± 5.23 |
| NetHack | 5 | 9.49 ± 3.82 | 4.77 ± 1.38 |
| **Average** | **255** | **72.84 ± 1.93** | **55.31 ± 1.94** |

Both columns come from BALROG's `eval.py` at revision `b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5`, on the same commit of our agent, with random seeds. The model makes the difference in BabyAI, where the only tool is a list of actions and the script moves at random, and it does better than the script in Crafter. It is also ahead in NetHack, but over five games that gap is within noise. In BabaIsAI, TextWorld and MiniHack the script does about as well as the model.

## How it works

One loop plays all six games. The model reads the text observation, a map or summary our code keeps from earlier observations, its own notes and what its last tools did. It answers with a short plan of tool calls. Code turns each call into single game actions, and asks the model again when the plan ends, a tool fails or something important changes. A few reflexes act without asking, such as hitting a zombie or skeleton that is next to you in Crafter. The code also answers or dismisses game prompts, the NetHack tools fight what is next to the hero and eat carried food when the hero is hungry, walking in Crafter digs through stone and coal, and TextWorld games start with `inventory`.

| Game | What the tools do |
|---|---|
| BabyAI | Nothing beyond sending a list of actions |
| BabaIsAI | A search planner on a copy of the level rebuilt from the text. The model picks which rule to make or break |
| TextWorld | A map of rooms and doors, plus tools that explore, fetch and cook |
| Crafter | A map, plus tools that gather, craft, fight, build shelters and grow the sapling |
| MiniHack | A map, plus explore, fight, search and item tools, including one that kicks a two-item pile apart to pick up both. Boxoban levels are solved by a search planner |
| NetHack | A map of each level, plus tools that descend, explore, fight, rest, eat, pray and use items |

## What it knows beforehand

The prompts carry general knowledge of each game and strategy tips. The tools also rely on how BALROG runs these games, which we learned from its source and from practice:

- **Scoring:** the NetHack prompt says how much progress each dungeon depth is worth. The prompts for BabaIsAI, TextWorld, Crafter and MiniHack give the action limit.
- **Game rules, in the prompts or built into the tools:** Crafter's world size, starting position, daylight cycle, sapling growth, and the health of zombies and skeletons. NetHack's safe corpses and when a prayer is likely to work. How far a ray reaches in MiniHack.
- **The two MiniHack Quest levels:** some help is aimed at them. The prompt says a ray of cold turns lava into floor, that unidentified wands and horns are worth trying, that a narrow gap is a good place to fight and that prayer will be refused. One tool splits a pile of items, which is how those levels start.
- **TextWorld:** the prompt describes BALROG's three kinds of game and says a key fits the lock with the same adjective. The tools know a list of common container words.
- **Crafter text:** the map code uses the order in which BALROG lists what is in view, and stays away from the edge of the world, where the text describes nothing.
- **MiniHack letters:** an inventory letter that is not in the action list is typed by sending the action that has the same key, for example `south` for `j`.
- **MiniHack last step:** a winning step that takes no game time scores zero, so the tools enter the stairs with a run where they can.

While playing it reads only the text observation: no images, hidden game state or seeds. It has no maps of particular levels. Nothing is remembered between episodes, no episode is retried, and no model was fine-tuned.

## How it was developed

- We practised on BALROG's own BabyAI, BabaIsAI, MiniHack, Crafter and NetHack tasks with our own seeds, and on TextWorld games we generated.
- Our agent played the shipped TextWorld games only in full runs and in two setup checks of one episode per task. We also ran the stock agent on them for a baseline. Our practice script runs TextWorld only on a games folder we give it, and we gave it our generated ones.
- We read public logs of earlier entries to see where they lose points, including commands from six of the shipped TextWorld games. The TextWorld module was written separately, by coding agents that had not been shown them.

**Full runs up to this entry** (the README of [our newer entry](../20261226_hov_agent_gpt-6.3-astra) lists every full run we made):

| Run | Average | BabyAI | BabaIsAI | TextWorld | Crafter | MiniHack | NetHack |
|---|---:|---:|---:|---:|---:|---:|---:|
| First run, older commit | 72.15 ± 1.82 | 100.0 | 98.3 | 70.0 | 69.5 | 87.5 | 7.5 |
| First run's commit, no LLM | 42.12 ± 1.82 | 10.0 | 20.8 | 62.7 | 56.4 | 97.5 | 5.3 |
| **This entry** | 72.84 ± 1.93 | 100.0 | 99.2 | 70.0 | 75.9 | 82.5 | 9.5 |
| Same commit as this entry, no LLM | 55.31 ± 1.94 | 12.0 | 94.2 | 69.8 | 63.6 | 87.5 | 4.8 |

After the first run a review of our own code found hints about the benchmark's levels, and we took them out for this entry: a MiniHack prompt line that pointed at the starting square, where the two Quest levels put their items, and TextWorld advice based on how treasure hunts are generated. We also fixed a TextWorld tool that kept repeating a refused command, a bug the review found in the logs of the first no-LLM run, which are of the shipped games. The first no-LLM run is not a fair picture of the tools, because its BabaIsAI script only made random moves.

## TextWorld covers few games

In BALROG, every worker process starts from the same place in the list of shipped TextWorld games. With 16 workers our 30 TextWorld episodes cover only about 7 different games (all 10 cooking episodes look like the same one), so the real uncertainty there is larger than the standard error shows. Other entries on this board that we checked have the same pattern.

## Settings

- Default config except `agent.type=custom` and the client fields. 16 workers, the default.
- `grok-4.6` through Azure, `reasoning_effort: low`, at most 8,192 output tokens per call, provider default temperature. The agent calls the API itself. BALROG's own client is not used, so the temperature, timeout and retry values in the episode files did not apply.
- 843 model calls, 1.32M input and 0.44M output tokens.
- 255 of 255 episodes completed. None crashed or was resumed.

The agent's code is not public, so `oss` is false.
