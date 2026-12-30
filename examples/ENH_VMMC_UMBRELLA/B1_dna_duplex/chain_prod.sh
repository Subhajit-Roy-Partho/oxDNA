#!/bin/bash
# after the window weights of a temperature exist, start its production farm (6 workers)
cd ~/oxdna_enh_vmmc/B1
for T in 72 66 78; do
  if [ $T != 72 ]; then python3 ../tools/window_adapt.py campaign_base.json win_T$T.json > win_T$T.log 2>&1; else while ! grep -q wrote win_T72.log 2>/dev/null; do sleep 20; done; fi
  mkdir -p prod_logs; ../tools/vmmc_farm run camp_prod_T$T.txt > prod_logs/farm_T$T.log 2>&1 &
done
wait
