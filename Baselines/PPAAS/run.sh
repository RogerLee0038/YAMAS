#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
exec python run.py > run.log 2>&1
