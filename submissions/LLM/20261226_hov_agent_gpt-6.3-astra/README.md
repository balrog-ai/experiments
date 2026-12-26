# HoV Agent (GPT-6.3-Astra + game tools)

**This is an agent score, not a zero-shot model score.** GPT-6.3 Astra plays through tools we wrote for each game, except for the first 170 steps of Crafter, which it plays without them. Several of the tools are strong on their own, so the table also shows a fixed script playing with the same tools and no language model.

| Environment | Episodes | With GPT-6.3 Astra | Fixed script, no LLM |
|---|---:|---:|---:|
| BabyAI | 50 | 100.00 ± 0.00 | 8.00 ± 3.84 |
| BabaIsAI | 120 | 98.33 ± 1.17 | 94.17 ± 2.14 |
| TextWorld | 30 | 73.33 ± 8.07 | 68.63 ± 7.67 |
| Crafter | 10 | 77.27 ± 2.87 | 65.91 ± 4.51 |
| MiniHack | 40 | 90.00 ± 4.74 | 85.00 ± 5.65 |
| NetHack | 5 | 8.11 ± 3.99 | 3.58 ± 1.38 |
| **Average** | **255** | **74.51 ± 1.77** | **54.21 ± 1.92** |

Both columns come from BALROG's `eval.py` at revision `b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5`, on the same commit of our agent, with random seeds.

Our earlier entry, [the same kind of agent with Grok 4.6](../20261225_hov_agent_grok-4.6), scored 72.84 ± 1.93. The difference is within noise, and the tools changed as well as the model, so this is not a comparison of the two models.

The model makes the difference in BabyAI, where the only tool is a list of actions and the script moves at random. About 15 of the 20 points between the two averages come from there. It is also ahead in Crafter, but most of that score comes from the opening without our tools, which the script does not have. In the other four games the model's lead over the script is less than two standard errors. NetHack, at 8.1 over five games, stays below the best entry on this board (13.2).

## How it works

One loop plays all six games. The model reads the text observation, a map or summary our code keeps from earlier observations, its own notes and what its last tools did. It answers with a short plan of tool calls. Code turns each call into single game actions, and asks the model again when the plan ends, a tool fails or something important changes.

**Crafter is played in two parts.** BALROG's own `naive` agent plays up to step 170: same prompt, one model call for each action, none of our tools. Then our tools take over, a few steps later if a zombie or skeleton is next to the player. By that point the `naive` agent had unlocked 137 of the 170 achievements in this run, or 62 of the 77 points. Our tools added the other 15 points.

**Some things happen without asking the model.** The code answers or dismisses game prompts, the NetHack tools eat carried food when the hero is hungry, walking in Crafter digs through stone and coal, and TextWorld games start with `inventory`.

| Game | What the tools do |
|---|---|
| BabyAI | Nothing beyond sending a list of actions |
| BabaIsAI | A search planner on a copy of the level rebuilt from the text. The model picks which rule to make or break |
| TextWorld | A map of rooms and doors, plus tools that explore, fetch and cook |
| Crafter | From step 170: a map, plus tools that gather, craft, hunt, build shelters and grow the sapling |
| MiniHack | A map, plus explore, fight, search and item tools, including one that kicks a two-item pile apart to pick up both. Boxoban levels are solved by a search planner |
| NetHack | A map of each level, plus tools that descend, explore, fight, rest, eat, pray and use items |

Changed since the Grok 4.6 entry:

- **Crafter:** the two-part play above. Our tools no longer hit a monster by themselves. They stop, show the model the tiles around it, and it decides.
- **NetHack:** the tools never attack unless told to. They stop when a monster comes next to the hero or the hero is hurt.
- **MiniHack:** exploring kicks locked doors open, and the kick tool warns once before an item would land in lava or water.
- **TextWorld:** exploring no longer breaks when a game starts without naming the room.

## What it knows beforehand

The prompts carry general knowledge of each game and strategy tips. The tools also rely on how BALROG runs these games, which we learned from its source and from practice:

- **Scoring:** the NetHack prompt says how much progress each dungeon depth and experience level is worth. The prompts for BabaIsAI, TextWorld, Crafter and MiniHack give the action limit.
- **Game rules, in the prompts or built into the tools:** Crafter's world size, starting position, daylight cycle, sapling growth, food and water rates, and the health and damage of zombies and skeletons. NetHack's safe corpses and when a prayer is likely to work. How far a ray reaches in MiniHack.
- **The two MiniHack Quest levels:** some help is aimed at them. The prompt says a ray of cold turns lava into floor, that unidentified wands and horns are worth trying, that a narrow gap is a good place to fight and that prayer will be refused. One tool splits a pile of items, which is how those levels start.
- **TextWorld:** the prompt describes BALROG's three kinds of game and says a key fits the lock with the same adjective. The tools know a list of common container words.
- **Crafter text:** the map code uses the order in which BALROG lists what is in view, and stays away from the edge of the world, where the text describes nothing.
- **MiniHack letters:** an inventory letter that is not in the action list is typed by sending the action that has the same key, for example `south` for `j`.
- **MiniHack last step:** a winning step that takes no game time scores zero, so the tools enter the stairs with a run where they can.

While playing it reads only the text observation: no images, hidden game state or seeds. It has no maps of particular levels. Nothing is remembered between episodes, no episode is retried, and no model was fine-tuned.

## How it was developed

- We practised on BALROG's own BabyAI, BabaIsAI, MiniHack, Crafter and NetHack tasks with our own seeds, and on TextWorld games we generated.
- Our agent played the shipped TextWorld games only in full runs and in short setup checks of one episode per task. We also ran the stock agent on them for a baseline. Our practice script runs TextWorld only on a games folder we give it, and we gave it our generated ones.
- We read public logs of earlier entries to see where they lose points, including commands from six of the shipped TextWorld games. The TextWorld module was written separately, by coding agents that had not been shown them.

**All full runs so far:**

| Run | Average | BabyAI | BabaIsAI | TextWorld | Crafter | MiniHack | NetHack |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grok 4.6, first run, older commit | 72.15 ± 1.82 | 100.0 | 98.3 | 70.0 | 69.5 | 87.5 | 7.5 |
| The first run's commit, no LLM | 42.12 ± 1.82 | 10.0 | 20.8 | 62.7 | 56.4 | 97.5 | 5.3 |
| Grok 4.6, the earlier entry | 72.84 ± 1.93 | 100.0 | 99.2 | 70.0 | 75.9 | 82.5 | 9.5 |
| The earlier entry's commit, no LLM | 55.31 ± 1.94 | 12.0 | 94.2 | 69.8 | 63.6 | 87.5 | 4.8 |
| A commit between the two entries, no LLM | 51.85 ± 1.90 | 10.0 | 95.8 | 68.6 | 54.5 | 80.0 | 2.1 |
| **This entry, GPT-6.3 Astra** | 74.51 ± 1.77 | 100.0 | 98.3 | 73.3 | 77.3 | 90.0 | 8.1 |
| Same commit as this entry, no LLM | 54.21 ± 1.92 | 8.0 | 94.2 | 68.6 | 65.9 | 85.0 | 3.6 |

After the first run a review of our own code found hints about the benchmark's levels, and we took them out: a MiniHack prompt line that pointed at the starting square, where the two Quest levels put their items, and TextWorld advice based on how treasure hunts are generated. We also fixed a TextWorld tool that kept repeating a refused command, a bug the review found in the logs of the first no-LLM run, which are of the shipped games. The first no-LLM run is not a fair picture of the tools, because its BabaIsAI script only made random moves.

## TextWorld covers few games

In BALROG, every worker process starts from the same place in the list of shipped TextWorld games. With 16 workers our 30 TextWorld episodes cover only about 5 different games, and all 10 treasure hunts look like the same one, so the real uncertainty there is larger than the standard error shows. Other entries on this board that we checked have the same pattern.

## Settings

- Default config except `agent.type=custom` and the client fields. 16 workers, the default.
- `gpt-6.3-astra` through ChatGPT, not the pay-per-call API, with reasoning effort `low` and the provider's default temperature. The agent makes the calls itself. BALROG's own client is not used, so the temperature, token limit, timeout and retry values in the episode files did not apply.
- 2,641 model calls, 4.72M input and 0.10M output tokens.
- 255 of 255 episodes completed. None crashed or was resumed.

The agent's code is not public, so `oss` is false.
