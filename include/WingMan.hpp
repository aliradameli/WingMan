#pragma once
// WingMan.hpp - the game-facing interface of WingMan (pure C++17, NO SFML).
//
// The game calls WingMan::decide() once per frame with plain numbers and gets
// back "jump or not". WingMan knows nothing about birds, pipes or SFML.
//
//   - Trainer mode  : decide() also records (state, action, reward, next state,
//                     done) transitions and trains a DQN online.
//   - Player mode   : decide() only runs a trained network loaded from a .bin
//                     file (no replay buffer, no training).

#include <cstddef>
#include <memory>
#include <string>

#include "DQNAgent.hpp"
#include "Network.hpp"
#include "Tensor.hpp"
#include "Types.hpp"

namespace wingman {

struct WingManConfig {
  // World height in the game's units (pixels). Required: used to normalize the
  // bird's y position and the vertical offsets to the gap centers.
  float windowHeight{0.0F};

  // How the two game constants are used to normalize (they are NOT network
  // inputs, since a constant carries no information at runtime):
  //   velocityY / (birdGravity * velocityTimeScale)
  //   dx        / (|worldVelocityX| * distanceTimeScale)
  // i.e. velocity is measured in "seconds of free fall" and horizontal
  // distance in "seconds until the pipe arrives".
  float velocityTimeScale{0.5F};
  float distanceTimeScale{2.0F};

  // Reward given for the PREVIOUS step, derived from `lastState`.
  float survivalReward{0.01F};  // lastState == true  (survived)
  float lossReward{-1.0F};      // lastState == false (lost; also ends the episode)
};

class WingMan {
 public:
  enum class Mode { Training, Inference };

  // Trainer: online DQN learning while the game runs.
  static WingMan createTrainer(const WingManConfig& config, const DQNConfig& dqn = DQNConfig{});

  // Player: loads a trained .bin (topology must be kObsSize -> ... -> kNumActions).
  static WingMan createPlayer(const WingManConfig& config, const std::string& modelPath);

  // Called once per game frame.
  //
  // Game state (raw game units, y grows DOWN):
  //   velocityY      bird vertical velocity
  //   positionY      bird vertical position (center)
  //   dxNext         horizontal distance to the next upcoming pipe  (pipe_x - bird_x)
  //   dyNext         vertical offset to that pipe's gap center       (gap_center_y - bird_y)
  //   dxSecond       horizontal distance to the second upcoming pipe
  //   dySecond       vertical offset to the second pipe's gap center
  // Game constants (used only for normalization, never fed to the network):
  //   worldVelocityX WORLD_VELOCITY_X (negative: pipes move left)
  //   birdGravity    BIRD_GRAVITY (> 0)
  // Outcome of the previous frame:
  //   lastState      true  = the bird survived the previous frame
  //                  false = the bird lost (collided / died) on the previous frame
  //
  // Returns true to jump, false to do nothing.
  //
  // Episode rule (trainer mode): when lastState is false the game has already
  // been reset, so this call carries the FIRST observation of a new episode.
  // WingMan stores the terminal transition for the old episode, drops the
  // previous-step link (a death frame never links into the next episode) and
  // starts a fresh link with the next call. The first call ever (or after
  // newEpisode()) has no previous step, so lastState is ignored there.
  //
  // Throws std::invalid_argument for non-finite inputs, worldVelocityX == 0 or
  // birdGravity <= 0.
  bool decide(float velocityY, float positionY, float dxNext, float dyNext, float dxSecond,
              float dySecond, float worldVelocityX, float birdGravity, bool lastState);

  // The normalization used by decide(), exposed for the game adapter and tests.
  // Every component is clamped to [-kObsClamp, kObsClamp].
  Observation normalize(float velocityY, float positionY, float dxNext, float dyNext,
                        float dxSecond, float dySecond, float worldVelocityX,
                        float birdGravity) const;

  static constexpr float kObsClamp = 3.0F;

  // Forget the previous-step link (call after resetting the game for reasons
  // other than a loss, e.g. the user restarted).
  void newEpisode() { hasPrev_ = false; }

  // Trainer mode: false = always greedy (still learns from what it observes).
  void setExploration(bool enabled) { explore_ = enabled; }

  // .bin persistence. loadModel() can be called at any time to switch
  // checkpoints; in trainer mode the topology must match the DQNConfig, in
  // player mode any valid kObsSize -> ... -> kNumActions model is accepted.
  void saveModel(const std::string& path) const;
  void loadModel(const std::string& path);

  Mode mode() const { return mode_; }
  const WingManConfig& config() const { return cfg_; }

  // Trainer-mode statistics (0 in player mode).
  std::size_t agentSteps() const;
  std::size_t updates() const;
  float epsilon() const;
  float lastLoss() const;

 private:
  explicit WingMan(const WingManConfig& config, Mode mode);

  WingManConfig cfg_;
  Mode mode_;
  std::unique_ptr<DQNAgent> agent_;  // trainer mode
  std::unique_ptr<Network> net_;     // player mode
  bool explore_{true};

  bool hasPrev_{false};
  Observation prevObs_{};
  Action prevAction_{Action::Idle};
  Vector input_;
};

}  // namespace wingman
