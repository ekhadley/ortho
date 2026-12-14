# laptop: waits for the box's screens (~/screen.log ends with SCREENS_DONE or SCREENS_FAILED), then copies the score files and the log back
S="/usr/bin/ssh -o LogLevel=ERROR -o ConnectTimeout=15"
until $S $1 'grep -qE "SCREENS_(DONE|FAILED)" ~/screen.log'; do sleep 30; done
rsync -rt -e "$S" $1:ortho/data/vectors/Qwen3.8-27B/screen_check/ data/vectors/Qwen3.8-27B/screen_check/
rsync -rt -e "$S" $1:screen.log $1:box_setup.log acts/screen_check/
rsync -rt -e "$S" $1:ortho/acts/screen_check/served acts/screen_check/
$S $1 'tail -c 150 ~/screen.log; date -u +%T'
