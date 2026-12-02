#include "Trainer.hpp"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <ostream>
#include <string>

namespace wingman {

Trainer::Trainer(IEnvironment& env, DQNAgent& agent, TrainConfig config, std::ostream* log)
    : env_(env),
      agent_(agent),
      cfg_(std::move(config)),
      log_(log),
      bestAvg_(-std::numeric_limits<float>::infinity()) {}

std::vector<EpisodeStats> Trainer::run() {
  std::vector<EpisodeStats> all;
  all.reserve(cfg_.episodes);

  const std::size_t window = std::max<std::size_t>(1, cfg_.logEvery);
  float windowReward = 0.0F;
  float windowSteps = 0.0F;
  std::size_t windowCount = 0;
  std::vector<float> recent;  // rewards of the last `window` episodes
  recent.reserve(window);

  for (std::size_t ep = 0; ep < cfg_.episodes; ++ep) {
    Observation obs = env_.reset(cfg_.envSeedBase + ep);

    EpisodeStats st;
    st.episode = ep;

    for (std::size_t step = 0; step < cfg_.maxStepsPerEpisode; ++step) {
      const Action a = agent_.act(obs, /*explore=*/true);
      const StepResult r = env_.step(a);

      Transition t;
      t.state = obs;
      t.action = a;
      t.reward = r.reward;
      t.nextState = r.observation;
      t.done = r.done;  // terminal only; a time-limit cut is NOT done
      agent_.observe(t);

      st.totalReward += r.reward;
      ++st.steps;
      obs = r.observation;
      if (r.done) {
        st.terminated = true;
        break;
      }
    }
    st.epsilon = agent_.epsilon();
    st.lastLoss = agent_.lastLoss();
    all.push_back(st);

    // Rolling window for logging / best-model tracking.
    if (recent.size() == window) recent.erase(recent.begin());
    recent.push_back(st.totalReward);
    windowReward += st.totalReward;
    windowSteps += static_cast<float>(st.steps);
    ++windowCount;

    if (recent.size() == window) {
      float sum = 0.0F;
      for (float v : recent) sum += v;
      const float avg = sum / static_cast<float>(window);
      if (avg > bestAvg_) {
        bestAvg_ = avg;
        if (!cfg_.bestModelPath.empty()) agent_.save(cfg_.bestModelPath);
      }
    }

    if (log_ != nullptr && cfg_.logEvery > 0 && (ep + 1) % cfg_.logEvery == 0) {
      const auto n = static_cast<float>(windowCount);
      *log_ << "ep " << std::setw(5) << (ep + 1) << " | avgReward " << std::fixed
            << std::setprecision(2) << std::setw(8) << windowReward / n << " | avgSteps "
            << std::setw(7) << windowSteps / n << " | eps " << std::setprecision(3) << st.epsilon
            << " | loss " << std::setprecision(4) << st.lastLoss << " | agentSteps "
            << agent_.steps() << '\n';
      windowReward = 0.0F;
      windowSteps = 0.0F;
      windowCount = 0;
    }

    if (cfg_.checkpointEvery > 0 && !cfg_.checkpointPrefix.empty() &&
        (ep + 1) % cfg_.checkpointEvery == 0) {
      agent_.save(cfg_.checkpointPrefix + "_ep" + std::to_string(ep + 1) + ".bin");
    }

    if (callback_ && !callback_(st)) break;
  }
  return all;
}

EvalResult evaluateGreedy(IEnvironment& env, IAgent& agent, std::size_t episodes,
                          std::uint64_t seedBase, std::size_t maxSteps) {
  EvalResult res;
  if (episodes == 0) return res;
  double rewardSum = 0.0;
  double stepSum = 0.0;
  for (std::size_t ep = 0; ep < episodes; ++ep) {
    Observation obs = env.reset(seedBase + ep);
    for (std::size_t step = 0; step < maxSteps; ++step) {
      const StepResult r = env.step(agent.act(obs, /*explore=*/false));
      rewardSum += static_cast<double>(r.reward);
      stepSum += 1.0;
      obs = r.observation;
      if (r.done) break;
    }
  }
  res.meanReward = static_cast<float>(rewardSum / static_cast<double>(episodes));
  res.meanSteps = static_cast<float>(stepSum / static_cast<double>(episodes));
  return res;
}

}  // namespace wingman
