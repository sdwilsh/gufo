#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>

namespace gufo::models::qwen3_tts {

/// The most codec steps one text token takes to speak, with a margin: about 4
/// in English at 150 words a minute, 5 at 110, and 6 for digit runs.
inline constexpr std::size_t kMostCodecStepsPerTextToken = 8;

struct TextFitInput {
  std::size_t text_tokens{0};
  std::size_t prompt_tokens{0};
  /// Whether the prompt holds the text. A Base clone with a transcript does
  /// not: it feeds the text past its reference frames one row per frame.
  bool prompt_holds_text{true};
  std::size_t context{0};
  std::size_t max_new_tokens{0};
  bool fit_text_to_max_new_tokens{false};
};

struct TextFit {
  std::size_t text_tokens{0};
  std::size_t maximum{0};

  [[nodiscard]] bool fits() const {
    return maximum != 0 && text_tokens <= maximum;
  }
};

/// A prompt that does not hold the text bounds it only when it leaves no room
/// at all.
[[nodiscard]] inline std::size_t ContextMaximum(const TextFitInput& input) {
  if (input.max_new_tokens > input.context) {
    return 0;
  }
  const std::size_t room = input.context - input.max_new_tokens;
  if (!input.prompt_holds_text) {
    return input.prompt_tokens <= room ? std::numeric_limits<std::size_t>::max()
                                       : 0;
  }
  const std::size_t other =
      input.prompt_tokens - std::min(input.text_tokens, input.prompt_tokens);
  return room - std::min(room, other);
}

[[nodiscard]] inline std::size_t SpeechMaximum(const TextFitInput& input) {
  return input.max_new_tokens / kMostCodecStepsPerTextToken;
}

[[nodiscard]] inline TextFit FitText(const TextFitInput& input) {
  const std::size_t context = ContextMaximum(input);
  return {.text_tokens = input.text_tokens,
          .maximum = input.fit_text_to_max_new_tokens
                         ? std::min(context, SpeechMaximum(input))
                         : context};
}

[[nodiscard]] inline std::string TooLongMessage(const TextFitInput& input,
                                                const TextFit& fit) {
  const std::string limits = "max_new_tokens " +
                             std::to_string(input.max_new_tokens) + " in the " +
                             std::to_string(input.context) + "-token context";
  if (fit.maximum != 0) {
    return "Qwen3-TTS input has " + std::to_string(fit.text_tokens) +
           " text tokens; one generation takes at most " +
           std::to_string(fit.maximum) + " with " + limits;
  }
  if (input.fit_text_to_max_new_tokens && SpeechMaximum(input) == 0) {
    return "Qwen3-TTS max_new_tokens " + std::to_string(input.max_new_tokens) +
           " speaks no text; it must be at least " +
           std::to_string(kMostCodecStepsPerTextToken);
  }
  const std::string prompt = "Qwen3-TTS prompt of " +
                             std::to_string(input.prompt_tokens) +
                             " tokens leaves no room for text with " + limits;
  if (input.prompt_tokens >= input.context) {
    return prompt;
  }
  return prompt + "; max_new_tokens can be at most " +
         std::to_string(input.context - input.prompt_tokens);
}

}  // namespace gufo::models::qwen3_tts
