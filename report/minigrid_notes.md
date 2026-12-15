Minigrid setup:
    - 10x10 grid environment with outer wall (or just say 8x8)
    - 3 agents:
        - start on the top left of the grid facing east
        - All use A2C algorithm
        - 7x7 egocentric view of the grid and can see through walls
        - regularization parameters: α is the policy entropy regularization coefficient and β is state entropy regularization
        - first has no regularization(α = β = 0)
        - second has policy entropy regularization(α = 0.01, β = 0)
        - third has both state and policy entropy(α = 0.01, β = 0.07)
            - state entropy only was not tested as the paper claim that policy entropy is needed to ensure training stability
                - Quotes from Paper:
                    - In the experiments reported in the main text, we include policy entropy regularization alongside state entropy to ensure stable training, following common practice. (See B.5)
                    -  Note that the state-entropy regularized policies are trained with some policy entropy regularization to favor training stability [2]. (See Section 5)
        - State entropy algorithm: K-nearest neighbor entropy estimator
            - uses (x, y) position + one-hot direction, not the 7x7 view (paper B.2)
            - kNN within each batch of 800 steps, averaged over the 5 nearest (incl. itself)
            - bonus = log(1 + distance) / running std, times β, added to the advantage
    - Goal:
        - single cell goal that gave out rewards r = 1 − 0.9 · (t / 200), t = steps taken (paper says 1 if reached, 0 otherwise)
        - If not reached reward would stay at 0
    - training: 
        - environment were always empty and goal was fixed to the bottom right corner
        - 3.000.000 steps from each agent, updates occurring with 800 steps split across 8 workers
            - if episode didn't end before update, agent would continue from where it left off in the next batch
        - 20 seeds as specified in the code, though paper claims it ran 25 seeds
    - Eval:
        - final checkpoint was evaluated on 800 episodes per perturbation (paper says 200)
        - Success rates and reward returns were reported
    - Bugs in the authors' code (fixed):
        - policy entropy decay was always on ("--ent_coef_decay False" read as True), so α went to 0 during training
        - eval dropped unfinished episodes, gave all 8 workers the same layouts and never checked if the goal was reached
        - wall always at the same location (see Claim 1)

    - Training results(show graph of path of each agent, not sure where it is in the repo)
        - ...


Claim 1: state entropy regularization protects against spatially correlated changes to the dynamics
- To test this claim, the paper used 2 different perturbations, which were a wall perturbation (random column x0, wall from (x0, 1) to (x0, 6)) and 7 random block perturbation
    - In the code due to a bug, the wall was always set to the same location(x = 4, from (4, 1) to (4, 5))
- Alongside reproducing the results with bug fixes, we randomized the wall location further by placing a 5-cell wall anywhere along the outer wall (36 layouts), as long as it doesn't cover the agent or goal. Also further incrementally increase random block count to see the effects
- With wall tests, we were able to reproduce the ordering of agents with State entropy coming out on top(0.90 success rate), followed by policy entropy (0.45) and no entropy (0.06)
    - Insight: assuming that wall location accidentally fixed like in the code and the results were brought to the paper, the performance difference between agents from original(fixed) to our reproduction(placed at the same y positions along x positions (x0 = 2 to 7)) and our extension(random location) kept shrinking, suggesting that experiment favored state entropy, even with the corrected reproduction
- Random blocks showed that state entropy outperform policy entropy significantly (0.71 vs 0.57), also with 10, 15 and 20 blocks
    - Problem: Random blocks aren't "correlated changes", the paper uses them as the case where policy entropy should do slightly better
- Conclusion:
    - wall perturbation does support to an extent the claim, though not to the extent as shown in the paper
    - Random blocks: state entropy wins here too -> its advantage is not specific to correlated changes

    
Claim 2: state entropy regularization gives robustness to ℓ1-type reward uncertainty 
- Claim was tested only with reward shift perturbation, where the goal was moved to a random point in the inner 6x6 of the grid
    - Technically a quite heavy l_1 type reward uncertainty with a budget of e=2, as it uses a budget of 1 to take out the reward from the bottom right corner and uses a budget of 1 to place it somewhere else
    - Other perturbations like putting negative rewards on the path were not used as the paper reports no such results and they wouldn't affect the success rate of the agent anyway (the code has a penalty tile, but it's never used)
- We extended the perturbation further by setting the rewards to the corners as we believed these were corners that the agent hasn't trained to reach
- Results:
    - we were able to reproduce the results of the paper, though with wider confidence intervals of both state and policy entropy mainly due to larger differences between seeds -> therefore state vs policy entropy not significant
    - Reward corner perturbations reveal first to us the preferred paths of no entropy and to an extent policy entropy 
        - no entropy reaches 50% success at step 8 and 100% success at step 24
        - all agents reach 100% -> corners are on their usual route, so it doesn't separate them
- Conclusion:
    - reproduction supports claim partially: state > policy > no entropy (0.92 / 0.77 / 0.02), but state vs policy not significant (p = 0.22)


Limitations:
- 20 seeds vs 25 seeds -> slightly larger 96% confidence intervals than in paper (only ~14%, rest comes from differences between seeds)
- only one coefficient tested for each regularizer, sweep would show the effects of different intensities of the regularizers
    - No manual tuning or hyper-parameter optimization of coefficient
- Starting direction bias, always looking east at the start -> bias for moving along the wall?
- No state-entropy only agent, relied on authors word on training stability being better with policy entropy included
- reward shift only covers one type of l_1 change



HUH? Should we mention this from the paper:
-  To isolate the effect of state entropy, we take a policy trained with both regularizations and continue training it for 2 million steps using only state entropy. (See B.5)
