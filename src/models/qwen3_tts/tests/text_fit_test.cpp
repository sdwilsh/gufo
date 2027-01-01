// CPU contracts of how much text one Qwen3-TTS generation takes. The edges are
// those measured with CustomVoice, whose prompt adds 11 tokens to the text.
#include "src/models/qwen3_tts/text_fit.hpp"

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using gufo::models::qwen3_tts::ContextMaximum;
using gufo::models::qwen3_tts::FitText;
using gufo::models::qwen3_tts::TextFit;
using gufo::models::qwen3_tts::TextFitInput;
using gufo::models::qwen3_tts::TooLongMessage;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_tts_text_fit_test: " << message << '\n';
    std::exit(1);
  }
}

constexpr std::size_t kContext = 4096;
constexpr std::size_t kCustomVoicePrompt = 11;

TextFitInput CustomVoice(std::size_t text_tokens, std::size_t max_new_tokens) {
  return {.text_tokens = text_tokens,
          .prompt_tokens = kCustomVoicePrompt + text_tokens,
          .prompt_holds_text = true,
          .context = kContext,
          .max_new_tokens = max_new_tokens};
}

void TestTheContextBoundIsTheMeasuredEdge() {
  Check(ContextMaximum(CustomVoice(1085, 3000)) == 1085,
        "1085 text tokens fit max_new_tokens 3000");
  Check(ContextMaximum(CustomVoice(1086, 3000)) < 1086,
        "1086 text tokens do not");
  Check(ContextMaximum(CustomVoice(3000, 1085)) >= 3000,
        "3000 text tokens fit max_new_tokens 1085");
  Check(ContextMaximum(CustomVoice(3000, 1086)) < 3000,
        "3000 text tokens do not fit max_new_tokens 1086");
}

void TestNoRoomForTextIsZero() {
  const TextFitInput input = CustomVoice(1, 8192);
  const TextFit fit = FitText(input);
  Check(fit.maximum == 0 && !fit.fits(), "max_new_tokens 8192 leaves none");
  Check(TooLongMessage(input, fit) ==
            "Qwen3-TTS prompt of 12 tokens leaves no room for text with "
            "max_new_tokens 8192 in the 4096-token context; max_new_tokens "
            "can be at most 4084",
        "the message names the largest max_new_tokens: " +
            TooLongMessage(input, fit));
  Check(ContextMaximum(CustomVoice(0, kContext - kCustomVoicePrompt)) == 0,
        "a prompt and max_new_tokens that fill the context leave none");
}

void TestAPromptWithoutTheTextBoundsOnlyItself() {
  TextFitInput clone{.text_tokens = 5000,
                     .prompt_tokens = 230,
                     .prompt_holds_text = false,
                     .context = kContext,
                     .max_new_tokens = 3000};
  Check(FitText(clone).fits(), "its text does not take context positions");
  clone.max_new_tokens = kContext - 230;
  Check(FitText(clone).fits(), "the prompt and max_new_tokens fill it");
  clone.max_new_tokens += 1;
  const TextFit fit = FitText(clone);
  Check(fit.maximum == 0 && !fit.fits(),
        "past the context no shorter text helps");
  clone.text_tokens = 0;
  Check(!FitText(clone).fits(), "not even an empty one");
}

void TestTheMessageNamesTheSizes() {
  const TextFitInput input = CustomVoice(1086, 3000);
  const TextFit fit = FitText(input);
  Check(!fit.fits() && fit.text_tokens == 1086, "1086 tokens do not fit");
  Check(TooLongMessage(input, fit) ==
            "Qwen3-TTS input has 1086 text tokens; one generation takes at "
            "most 1085 with max_new_tokens 3000 in the 4096-token context",
        "the message: " + TooLongMessage(input, fit));
}

}  // namespace

int main() {
  TestTheContextBoundIsTheMeasuredEdge();
  TestNoRoomForTextIsZero();
  TestAPromptWithoutTheTextBoundsOnlyItself();
  TestTheMessageNamesTheSizes();
  return 0;
}
