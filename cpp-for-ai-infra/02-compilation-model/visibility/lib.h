// lib.h
#pragma once
#define MY_API __attribute__((visibility("default")))
MY_API int exported();
int unmarked();
