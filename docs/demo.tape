# Terminal demo for the README, rendered with VHS (https://github.com/charmbracelet/vhs):
#
#   pip install -e .          # so `replayagent` is on PATH
#   vhs docs/demo.tape        # writes docs/demo.gif
#
# Runs in a throwaway folder and needs no API keys. About 20 seconds.

Output docs/demo.gif

Set Shell "bash"
Set FontSize 18
Set Width 1200
Set Height 760
Set Padding 24
Set TypingSpeed 45ms
Set Theme "Catppuccin Mocha"

Hide
Type "export DEMO=$(mktemp -d) && cd $DEMO && clear"
Enter
Show

Type "replayagent init"
Enter
Sleep 1.2s

Type "replayagent record --model gpt-4o --query 'reset my password'"
Enter
Sleep 1.5s

Type "replayagent list"
Enter
Sleep 1.5s

Hide
Type "RUN=$(ls -t .replayagent/runs | head -1 | cut -d. -f1)"
Enter
Show

# Replay that run on a cheaper model. The demo agent's answer names the
# model, so the exact-match judge fails and the command exits 1, as it would in CI.
Type "replayagent replay $RUN --model gpt-4o-mini"
Enter
Sleep 4s

Type "echo exit code: $?"
Enter
Sleep 3s
