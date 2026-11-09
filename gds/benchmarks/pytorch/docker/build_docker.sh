#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


cd ..
docker build -t pytorch-gds-benchmarks:latest \
       -f docker/Dockerfile .
