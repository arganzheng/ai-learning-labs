; ModuleID = 'TVMMod'
source_filename = "TVMMod"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-conda-linux-gnu"

@.str = private constant [10 x i8] c"TypeError\00", align 1
@.str.1 = private constant [10 x i8] c"Expected \00", align 1
@.str.2 = private constant [2 x i8] c"3\00", align 1
@.str.3 = private constant [11 x i8] c" arguments\00", align 1
@.str.4 = private constant [19 x i8] c" when calling:\0A  `\00", align 1
@.str.5 = private constant [101 x i8] c"main(A: Tensor([128, 128], float32), B: Tensor([128, 128], float32), C: Tensor([128, 128], float32))\00", align 1
@.str.6 = private constant [2 x i8] c"`\00", align 1
@.str.7 = private constant [21 x i8] c"args pointer is NULL\00", align 1
@.str.8 = private constant [30 x i8] c"Mismatched type on argument #\00", align 1
@.str.9 = private constant [2 x i8] c"0\00", align 1
@.str.10 = private constant [15 x i8] c"`,\0A  expected \00", align 1
@.str.11 = private constant [7 x i8] c"Tensor\00", align 1
@.str.12 = private constant [2 x i8] c"1\00", align 1
@.str.13 = private constant [2 x i8] c"2\00", align 1
@.str.14 = private constant [11 x i8] c"ValueError\00", align 1
@.str.15 = private constant [12 x i8] c"Mismatched \00", align 1
@.str.16 = private constant [2 x i8] c"A\00", align 1
@.str.17 = private constant [20 x i8] c".ndim on argument #\00", align 1
@.str.18 = private constant [21 x i8] c".dtype on argument #\00", align 1
@.str.19 = private constant [8 x i8] c"float32\00", align 1
@.str.20 = private constant [27 x i8] c".device_type on argument #\00", align 1
@.str.21 = private constant [4 x i8] c"cpu\00", align 1
@.str.22 = private constant [2 x i8] c"B\00", align 1
@.str.23 = private constant [2 x i8] c"C\00", align 1
@.str.24 = private constant [23 x i8] c".strides on argument #\00", align 1
@.str.25 = private constant [34 x i8] c"`,\0A  expected to be compact array\00", align 1
@.str.26 = private constant [36 x i8] c" data pointer is NULL on argument #\00", align 1
@.str.27 = private constant [36 x i8] c"`,\0A  expected non-NULL data pointer\00", align 1
@.str.28 = private constant [12 x i8] c"B.device_id\00", align 1
@.str.29 = private constant [15 x i8] c" on argument #\00", align 1
@.str.30 = private constant [24 x i8] c"`,\0A  expected to match \00", align 1
@.str.31 = private constant [12 x i8] c"A.device_id\00", align 1
@.str.32 = private constant [12 x i8] c"C.device_id\00", align 1
@.str.33 = private constant [9 x i8] c"Invalid \00", align 1
@.str.34 = private constant [11 x i8] c"A.shape[0]\00", align 1
@.str.35 = private constant [4 x i8] c"128\00", align 1
@.str.36 = private constant [11 x i8] c"A.shape[1]\00", align 1
@.str.37 = private constant [14 x i8] c"A.byte_offset\00", align 1
@.str.38 = private constant [11 x i8] c"B.shape[0]\00", align 1
@.str.39 = private constant [11 x i8] c"B.shape[1]\00", align 1
@.str.40 = private constant [14 x i8] c"B.byte_offset\00", align 1
@.str.41 = private constant [11 x i8] c"C.shape[0]\00", align 1
@.str.42 = private constant [11 x i8] c"C.shape[1]\00", align 1
@.str.43 = private constant [14 x i8] c"C.byte_offset\00", align 1
@__TVMBackendAllocWorkspace = linkonce dllexport local_unnamed_addr global ptr null, align 8
@__TVMBackendFreeWorkspace = linkonce dllexport local_unnamed_addr global ptr null, align 8
@llvm.global_ctors = appending global [0 x { i32, ptr, ptr }] zeroinitializer

define dllexport range(i32 -1, 1) i32 @__tvm_ffi_main(ptr noalias readnone captures(none) %self_handle, ptr noalias readonly captures(address_is_null) %args, i32 %num_args, ptr noalias readnone captures(none) %result) local_unnamed_addr #0 !dbg !5 {
entry:
    #dbg_value(ptr %self_handle, !11, !DIExpression(), !15)
    #dbg_value(ptr %args, !12, !DIExpression(), !15)
    #dbg_value(i32 %num_args, !13, !DIExpression(), !15)
    #dbg_value(ptr %result, !14, !DIExpression(), !15)
  %0 = icmp eq i32 %num_args, 3, !dbg !15
  br i1 %0, label %assert_end, label %assert_fail, !dbg !15, !prof !16

common.ret:                                       ; preds = %assert_end78, %assert_fail77, %assert_fail75, %assert_fail73, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail43, %assert_fail41, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ -1, %assert_fail73 ], [ -1, %assert_fail75 ], [ -1, %assert_fail77 ], [ %145, %assert_end78 ]
  ret i32 %common.ret.op, !dbg !15

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.2, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.6), !dbg !15
  br label %common.ret, !dbg !15

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !15
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !15, !prof !17

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.6, ptr null, ptr null), !dbg !15
  br label %common.ret, !dbg !15

assert_end2:                                      ; preds = %assert_end
  %A.type_index = load i32, ptr %args, align 4, !dbg !15
    #dbg_value(i32 %A.type_index, !18, !DIExpression(), !15)
    #dbg_value(i32 %A.type_index, !18, !DIExpression(), !15)
  %A.type_index.fr = freeze i32 %A.type_index, !dbg !15
  %1 = icmp sgt i32 %A.type_index.fr, 63, !dbg !15
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !15

switch.early.test:                                ; preds = %assert_end2
  switch i32 %A.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !15, !prof !19

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret, !dbg !15

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %A.type_index.fr, 70, !dbg !15
  br i1 %2, label %if_then, label %if_else, !dbg !15

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds nuw i8, ptr %args, i64 8, !dbg !15
  %4 = load ptr, ptr %3, align 8, !dbg !15
  %5 = getelementptr inbounds nuw i8, ptr %4, i64 24, !dbg !15
  br label %if_end, !dbg !15

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds nuw i8, ptr %args, i64 8, !dbg !15
  %7 = load ptr, ptr %6, align 8, !dbg !15
  br label %if_end, !dbg !15

if_end:                                           ; preds = %if_else, %if_then
  %A.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !15
    #dbg_declare(ptr %A.handle, !20, !DIExpression(), !15)
    #dbg_declare(ptr %A.handle, !20, !DIExpression(), !15)
  %8 = getelementptr inbounds nuw i8, ptr %args, i64 16, !dbg !15
  %B.type_index = load i32, ptr %8, align 4, !dbg !15
    #dbg_value(i32 %B.type_index, !21, !DIExpression(), !15)
    #dbg_value(i32 %B.type_index, !21, !DIExpression(), !15)
  %B.type_index.fr = freeze i32 %B.type_index, !dbg !15
  %9 = icmp sgt i32 %B.type_index.fr, 63, !dbg !15
  br i1 %9, label %assert_end6, label %switch.early.test79, !dbg !15

switch.early.test79:                              ; preds = %if_end
  switch i32 %B.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !15, !prof !19

assert_fail5:                                     ; preds = %switch.early.test79
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret, !dbg !15

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %B.type_index.fr, 70, !dbg !15
  br i1 %10, label %if_then7, label %if_else8, !dbg !15

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds nuw i8, ptr %args, i64 24, !dbg !15
  %12 = load ptr, ptr %11, align 8, !dbg !15
  %13 = getelementptr inbounds nuw i8, ptr %12, i64 24, !dbg !15
  br label %if_end9, !dbg !15

if_else8:                                         ; preds = %switch.early.test79, %switch.early.test79, %switch.early.test79, %assert_end6
  %14 = getelementptr inbounds nuw i8, ptr %args, i64 24, !dbg !15
  %15 = load ptr, ptr %14, align 8, !dbg !15
  br label %if_end9, !dbg !15

if_end9:                                          ; preds = %if_else8, %if_then7
  %B.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !15
    #dbg_declare(ptr %B.handle, !22, !DIExpression(), !15)
    #dbg_declare(ptr %B.handle, !22, !DIExpression(), !15)
  %16 = getelementptr inbounds nuw i8, ptr %args, i64 32, !dbg !15
  %C.type_index = load i32, ptr %16, align 4, !dbg !15
    #dbg_value(i32 %C.type_index, !23, !DIExpression(), !15)
    #dbg_value(i32 %C.type_index, !23, !DIExpression(), !15)
  %C.type_index.fr = freeze i32 %C.type_index, !dbg !15
  %17 = icmp sgt i32 %C.type_index.fr, 63, !dbg !15
  br i1 %17, label %assert_end11, label %switch.early.test80, !dbg !15

switch.early.test80:                              ; preds = %if_end9
  switch i32 %C.type_index.fr, label %assert_fail10 [
    i32 0, label %if_else13
    i32 4, label %if_else13
    i32 7, label %if_else13
  ], !dbg !15, !prof !19

assert_fail10:                                    ; preds = %switch.early.test80
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret, !dbg !15

assert_end11:                                     ; preds = %if_end9
  %18 = icmp eq i32 %C.type_index.fr, 70, !dbg !15
  br i1 %18, label %if_then12, label %if_else13, !dbg !15

if_then12:                                        ; preds = %assert_end11
  %19 = getelementptr inbounds nuw i8, ptr %args, i64 40, !dbg !15
  %20 = load ptr, ptr %19, align 8, !dbg !15
  %21 = getelementptr inbounds nuw i8, ptr %20, i64 24, !dbg !15
  br label %if_end14, !dbg !15

if_else13:                                        ; preds = %switch.early.test80, %switch.early.test80, %switch.early.test80, %assert_end11
  %22 = getelementptr inbounds nuw i8, ptr %args, i64 40, !dbg !15
  %23 = load ptr, ptr %22, align 8, !dbg !15
  br label %if_end14, !dbg !15

if_end14:                                         ; preds = %if_else13, %if_then12
  %C.handle = phi ptr [ %21, %if_then12 ], [ %23, %if_else13 ], !dbg !15
    #dbg_declare(ptr %C.handle, !24, !DIExpression(), !15)
    #dbg_declare(ptr %C.handle, !24, !DIExpression(), !15)
  %.not81 = icmp eq ptr %A.handle, null, !dbg !15
  br i1 %.not81, label %assert_fail15, label %assert_end16, !dbg !15, !prof !17

assert_fail15:                                    ; preds = %if_end14
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret, !dbg !15

assert_end16:                                     ; preds = %if_end14
  %24 = getelementptr inbounds nuw i8, ptr %A.handle, i64 16, !dbg !15
  %25 = load i32, ptr %24, align 4, !dbg !15
  %26 = icmp eq i32 %25, 2, !dbg !15
  br i1 %26, label %assert_end18, label %assert_fail17, !dbg !15, !prof !16

assert_fail17:                                    ; preds = %assert_end16
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !15
  br label %common.ret, !dbg !15

assert_end18:                                     ; preds = %assert_end16
  %27 = getelementptr inbounds nuw i8, ptr %A.handle, i64 22, !dbg !15
  %28 = load i16, ptr %27, align 2, !dbg !15
  %29 = icmp eq i16 %28, 1, !dbg !15
  %30 = getelementptr inbounds nuw i8, ptr %A.handle, i64 21, !dbg !15
  %31 = load i8, ptr %30, align 1, !dbg !15
  %32 = icmp eq i8 %31, 32, !dbg !15
  %33 = getelementptr inbounds nuw i8, ptr %A.handle, i64 20, !dbg !15
  %34 = load i8, ptr %33, align 2, !dbg !15
  %35 = icmp eq i8 %34, 2, !dbg !15
  %36 = and i1 %32, %35, !dbg !15
  %37 = and i1 %29, %36, !dbg !15
  br i1 %37, label %assert_end20, label %assert_fail19, !dbg !15, !prof !16

assert_fail19:                                    ; preds = %assert_end18
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !15
  br label %common.ret, !dbg !15

assert_end20:                                     ; preds = %assert_end18
  %38 = getelementptr inbounds nuw i8, ptr %A.handle, i64 24, !dbg !15
  %main.A_shape = load ptr, ptr %38, align 8, !dbg !15
    #dbg_declare(ptr %main.A_shape, !25, !DIExpression(), !15)
    #dbg_declare(ptr %main.A_shape, !25, !DIExpression(), !15)
  %39 = getelementptr inbounds nuw i8, ptr %A.handle, i64 32, !dbg !15
  %main.A_strides = load ptr, ptr %39, align 8, !dbg !15
    #dbg_declare(ptr %main.A_strides, !28, !DIExpression(), !15)
    #dbg_declare(ptr %main.A_strides, !28, !DIExpression(), !15)
  %40 = getelementptr inbounds nuw i8, ptr %A.handle, i64 8, !dbg !15
  %41 = load i32, ptr %40, align 8, !dbg !15
  %42 = icmp eq i32 %41, 1, !dbg !15
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !15, !prof !16

assert_fail21:                                    ; preds = %assert_end20
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !15
  br label %common.ret, !dbg !15

assert_end22:                                     ; preds = %assert_end20
  %43 = getelementptr inbounds nuw i8, ptr %A.handle, i64 12, !dbg !15
  %dev_id = load i32, ptr %43, align 4, !dbg !15
    #dbg_value(i32 %dev_id, !29, !DIExpression(), !15)
    #dbg_value(i32 %dev_id, !29, !DIExpression(), !15)
  %.not82 = icmp eq ptr %B.handle, null, !dbg !15
  br i1 %.not82, label %assert_fail23, label %assert_end24, !dbg !15, !prof !17

assert_fail23:                                    ; preds = %assert_end22
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret, !dbg !15

assert_end24:                                     ; preds = %assert_end22
  %44 = getelementptr inbounds nuw i8, ptr %B.handle, i64 16, !dbg !15
  %45 = load i32, ptr %44, align 4, !dbg !15
  %46 = icmp eq i32 %45, 2, !dbg !15
  br i1 %46, label %assert_end26, label %assert_fail25, !dbg !15, !prof !16

assert_fail25:                                    ; preds = %assert_end24
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !15
  br label %common.ret, !dbg !15

assert_end26:                                     ; preds = %assert_end24
  %47 = getelementptr inbounds nuw i8, ptr %B.handle, i64 22, !dbg !15
  %48 = load i16, ptr %47, align 2, !dbg !15
  %49 = icmp eq i16 %48, 1, !dbg !15
  %50 = getelementptr inbounds nuw i8, ptr %B.handle, i64 21, !dbg !15
  %51 = load i8, ptr %50, align 1, !dbg !15
  %52 = icmp eq i8 %51, 32, !dbg !15
  %53 = getelementptr inbounds nuw i8, ptr %B.handle, i64 20, !dbg !15
  %54 = load i8, ptr %53, align 2, !dbg !15
  %55 = icmp eq i8 %54, 2, !dbg !15
  %56 = and i1 %52, %55, !dbg !15
  %57 = and i1 %49, %56, !dbg !15
  br i1 %57, label %assert_end28, label %assert_fail27, !dbg !15, !prof !16

assert_fail27:                                    ; preds = %assert_end26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !15
  br label %common.ret, !dbg !15

assert_end28:                                     ; preds = %assert_end26
  %58 = getelementptr inbounds nuw i8, ptr %B.handle, i64 24, !dbg !15
  %main.B_shape = load ptr, ptr %58, align 8, !dbg !15
    #dbg_declare(ptr %main.B_shape, !30, !DIExpression(), !15)
    #dbg_declare(ptr %main.B_shape, !30, !DIExpression(), !15)
  %59 = getelementptr inbounds nuw i8, ptr %B.handle, i64 32, !dbg !15
  %main.B_strides = load ptr, ptr %59, align 8, !dbg !15
    #dbg_declare(ptr %main.B_strides, !31, !DIExpression(), !15)
    #dbg_declare(ptr %main.B_strides, !31, !DIExpression(), !15)
  %60 = getelementptr inbounds nuw i8, ptr %B.handle, i64 8, !dbg !15
  %61 = load i32, ptr %60, align 8, !dbg !15
  %62 = icmp eq i32 %61, 1, !dbg !15
  br i1 %62, label %assert_end30, label %assert_fail29, !dbg !15, !prof !16

assert_fail29:                                    ; preds = %assert_end28
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !15
  br label %common.ret, !dbg !15

assert_end30:                                     ; preds = %assert_end28
  %.not83 = icmp eq ptr %C.handle, null, !dbg !15
  br i1 %.not83, label %assert_fail31, label %assert_end32, !dbg !15, !prof !17

assert_fail31:                                    ; preds = %assert_end30
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret, !dbg !15

assert_end32:                                     ; preds = %assert_end30
  %63 = getelementptr inbounds nuw i8, ptr %C.handle, i64 16, !dbg !15
  %64 = load i32, ptr %63, align 4, !dbg !15
  %65 = icmp eq i32 %64, 2, !dbg !15
  br i1 %65, label %assert_end34, label %assert_fail33, !dbg !15, !prof !16

assert_fail33:                                    ; preds = %assert_end32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.17, ptr nonnull @.str.13, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !15
  br label %common.ret, !dbg !15

assert_end34:                                     ; preds = %assert_end32
  %66 = getelementptr inbounds nuw i8, ptr %C.handle, i64 22, !dbg !15
  %67 = load i16, ptr %66, align 2, !dbg !15
  %68 = icmp eq i16 %67, 1, !dbg !15
  %69 = getelementptr inbounds nuw i8, ptr %C.handle, i64 21, !dbg !15
  %70 = load i8, ptr %69, align 1, !dbg !15
  %71 = icmp eq i8 %70, 32, !dbg !15
  %72 = getelementptr inbounds nuw i8, ptr %C.handle, i64 20, !dbg !15
  %73 = load i8, ptr %72, align 2, !dbg !15
  %74 = icmp eq i8 %73, 2, !dbg !15
  %75 = and i1 %71, %74, !dbg !15
  %76 = and i1 %68, %75, !dbg !15
  br i1 %76, label %assert_end36, label %assert_fail35, !dbg !15, !prof !16

assert_fail35:                                    ; preds = %assert_end34
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.18, ptr nonnull @.str.13, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !15
  br label %common.ret, !dbg !15

assert_end36:                                     ; preds = %assert_end34
  %77 = getelementptr inbounds nuw i8, ptr %C.handle, i64 24, !dbg !15
  %main.C_shape = load ptr, ptr %77, align 8, !dbg !15
    #dbg_declare(ptr %main.C_shape, !32, !DIExpression(), !15)
    #dbg_declare(ptr %main.C_shape, !32, !DIExpression(), !15)
  %78 = getelementptr inbounds nuw i8, ptr %C.handle, i64 32, !dbg !15
  %main.C_strides = load ptr, ptr %78, align 8, !dbg !15
    #dbg_declare(ptr %main.C_strides, !33, !DIExpression(), !15)
    #dbg_declare(ptr %main.C_strides, !33, !DIExpression(), !15)
  %79 = getelementptr inbounds nuw i8, ptr %C.handle, i64 8, !dbg !15
  %80 = load i32, ptr %79, align 8, !dbg !15
  %81 = icmp eq i32 %80, 1, !dbg !15
  br i1 %81, label %assert_end38, label %assert_fail37, !dbg !15, !prof !16

assert_fail37:                                    ; preds = %assert_end36
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.20, ptr nonnull @.str.13, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !15
  br label %common.ret, !dbg !15

assert_end38:                                     ; preds = %assert_end36
  %.not84 = icmp eq ptr %main.A_strides, null, !dbg !15
  br i1 %.not84, label %if_end40, label %if_then39, !dbg !15, !prof !17

if_then39:                                        ; preds = %assert_end38
  %82 = load i64, ptr %main.A_strides, align 8, !dbg !15
  %83 = and i64 %82, 4294967295, !dbg !15
  %84 = icmp eq i64 %83, 128, !dbg !15
  %85 = getelementptr inbounds nuw i8, ptr %main.A_strides, i64 8, !dbg !15
  %86 = load i64, ptr %85, align 8, !dbg !15
  %87 = and i64 %86, 4294967295, !dbg !15
  %88 = icmp eq i64 %87, 1, !dbg !15
  %89 = and i1 %84, %88, !dbg !15
  br i1 %89, label %if_end40, label %assert_fail41, !dbg !15, !prof !16

if_end40:                                         ; preds = %if_then39, %assert_end38
  %90 = load ptr, ptr %A.handle, align 8, !dbg !15
  %.not85 = icmp eq ptr %90, null, !dbg !15
  br i1 %.not85, label %assert_fail43, label %assert_end44, !dbg !15, !prof !17

assert_fail41:                                    ; preds = %if_then39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.25, ptr null), !dbg !15
  br label %common.ret, !dbg !15

assert_fail43:                                    ; preds = %if_end40
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.16, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.27), !dbg !15
  br label %common.ret, !dbg !15

assert_end44:                                     ; preds = %if_end40
  %.not86 = icmp eq ptr %main.B_strides, null, !dbg !15
  br i1 %.not86, label %if_end46, label %if_then45, !dbg !15, !prof !17

if_then45:                                        ; preds = %assert_end44
  %91 = load i64, ptr %main.B_strides, align 8, !dbg !15
  %92 = and i64 %91, 4294967295, !dbg !15
  %93 = icmp eq i64 %92, 128, !dbg !15
  %94 = getelementptr inbounds nuw i8, ptr %main.B_strides, i64 8, !dbg !15
  %95 = load i64, ptr %94, align 8, !dbg !15
  %96 = and i64 %95, 4294967295, !dbg !15
  %97 = icmp eq i64 %96, 1, !dbg !15
  %98 = and i1 %93, %97, !dbg !15
  br i1 %98, label %if_end46, label %assert_fail47, !dbg !15, !prof !16

if_end46:                                         ; preds = %if_then45, %assert_end44
  %99 = getelementptr inbounds nuw i8, ptr %B.handle, i64 12, !dbg !15
  %100 = load i32, ptr %99, align 4, !dbg !15
  %101 = icmp eq i32 %dev_id, %100, !dbg !15
  br i1 %101, label %assert_end50, label %assert_fail49, !dbg !15, !prof !16

assert_fail47:                                    ; preds = %if_then45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.25, ptr null), !dbg !15
  br label %common.ret, !dbg !15

assert_fail49:                                    ; preds = %if_end46
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.28, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.30, ptr nonnull @.str.31), !dbg !15
  br label %common.ret, !dbg !15

assert_end50:                                     ; preds = %if_end46
  %102 = load ptr, ptr %B.handle, align 8, !dbg !15
  %.not87 = icmp eq ptr %102, null, !dbg !15
  br i1 %.not87, label %assert_fail51, label %assert_end52, !dbg !15, !prof !17

assert_fail51:                                    ; preds = %assert_end50
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.22, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.27), !dbg !15
  br label %common.ret, !dbg !15

assert_end52:                                     ; preds = %assert_end50
  %.not88 = icmp eq ptr %main.C_strides, null, !dbg !15
  br i1 %.not88, label %if_end54, label %if_then53, !dbg !15, !prof !17

if_then53:                                        ; preds = %assert_end52
  %103 = load i64, ptr %main.C_strides, align 8, !dbg !15
  %104 = and i64 %103, 4294967295, !dbg !15
  %105 = icmp eq i64 %104, 128, !dbg !15
  %106 = getelementptr inbounds nuw i8, ptr %main.C_strides, i64 8, !dbg !15
  %107 = load i64, ptr %106, align 8, !dbg !15
  %108 = and i64 %107, 4294967295, !dbg !15
  %109 = icmp eq i64 %108, 1, !dbg !15
  %110 = and i1 %105, %109, !dbg !15
  br i1 %110, label %if_end54, label %assert_fail55, !dbg !15, !prof !16

if_end54:                                         ; preds = %if_then53, %assert_end52
  %111 = getelementptr inbounds nuw i8, ptr %C.handle, i64 12, !dbg !15
  %112 = load i32, ptr %111, align 4, !dbg !15
  %113 = icmp eq i32 %dev_id, %112, !dbg !15
  br i1 %113, label %assert_end58, label %assert_fail57, !dbg !15, !prof !16

assert_fail55:                                    ; preds = %if_then53
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.24, ptr nonnull @.str.13, ptr nonnull @.str.25, ptr null), !dbg !15
  br label %common.ret, !dbg !15

assert_fail57:                                    ; preds = %if_end54
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.32, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.30, ptr nonnull @.str.31), !dbg !15
  br label %common.ret, !dbg !15

assert_end58:                                     ; preds = %if_end54
  %114 = load ptr, ptr %C.handle, align 8, !dbg !15
  %.not89 = icmp eq ptr %114, null, !dbg !15
  br i1 %.not89, label %assert_fail59, label %assert_end60, !dbg !15, !prof !17

assert_fail59:                                    ; preds = %assert_end58
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.23, ptr nonnull @.str.26, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.27), !dbg !15
  br label %common.ret, !dbg !15

assert_end60:                                     ; preds = %assert_end58
  %115 = load i64, ptr %main.A_shape, align 8, !dbg !15
  %116 = and i64 %115, 4294967295, !dbg !15
  %117 = icmp eq i64 %116, 128, !dbg !15
  br i1 %117, label %assert_end62, label %assert_fail61, !dbg !15, !prof !16

assert_fail61:                                    ; preds = %assert_end60
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.34, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !15
  br label %common.ret, !dbg !15

assert_end62:                                     ; preds = %assert_end60
  %118 = getelementptr inbounds nuw i8, ptr %main.A_shape, i64 8, !dbg !15
  %119 = load i64, ptr %118, align 8, !dbg !15
  %120 = and i64 %119, 4294967295, !dbg !15
  %121 = icmp eq i64 %120, 128, !dbg !15
  br i1 %121, label %assert_end64, label %assert_fail63, !dbg !15, !prof !16

assert_fail63:                                    ; preds = %assert_end62
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.36, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !15
  br label %common.ret, !dbg !15

assert_end64:                                     ; preds = %assert_end62
  %122 = getelementptr inbounds nuw i8, ptr %A.handle, i64 40, !dbg !15
  %123 = load i64, ptr %122, align 8, !dbg !15
  %124 = icmp eq i64 %123, 0, !dbg !15
  br i1 %124, label %assert_end66, label %assert_fail65, !dbg !15, !prof !16

assert_fail65:                                    ; preds = %assert_end64
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.37, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !15
  br label %common.ret, !dbg !15

assert_end66:                                     ; preds = %assert_end64
  %125 = load i64, ptr %main.B_shape, align 8, !dbg !15
  %126 = and i64 %125, 4294967295, !dbg !15
  %127 = icmp eq i64 %126, 128, !dbg !15
  br i1 %127, label %assert_end68, label %assert_fail67, !dbg !15, !prof !16

assert_fail67:                                    ; preds = %assert_end66
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.38, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !15
  br label %common.ret, !dbg !15

assert_end68:                                     ; preds = %assert_end66
  %128 = getelementptr inbounds nuw i8, ptr %main.B_shape, i64 8, !dbg !15
  %129 = load i64, ptr %128, align 8, !dbg !15
  %130 = and i64 %129, 4294967295, !dbg !15
  %131 = icmp eq i64 %130, 128, !dbg !15
  br i1 %131, label %assert_end70, label %assert_fail69, !dbg !15, !prof !16

assert_fail69:                                    ; preds = %assert_end68
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.39, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !15
  br label %common.ret, !dbg !15

assert_end70:                                     ; preds = %assert_end68
  %132 = getelementptr inbounds nuw i8, ptr %B.handle, i64 40, !dbg !15
  %133 = load i64, ptr %132, align 8, !dbg !15
  %134 = icmp eq i64 %133, 0, !dbg !15
  br i1 %134, label %assert_end72, label %assert_fail71, !dbg !15, !prof !16

assert_fail71:                                    ; preds = %assert_end70
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.40, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !15
  br label %common.ret, !dbg !15

assert_end72:                                     ; preds = %assert_end70
  %135 = load i64, ptr %main.C_shape, align 8, !dbg !15
  %136 = and i64 %135, 4294967295, !dbg !15
  %137 = icmp eq i64 %136, 128, !dbg !15
  br i1 %137, label %assert_end74, label %assert_fail73, !dbg !15, !prof !16

assert_fail73:                                    ; preds = %assert_end72
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.41, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !15
  br label %common.ret, !dbg !15

assert_end74:                                     ; preds = %assert_end72
  %138 = getelementptr inbounds nuw i8, ptr %main.C_shape, i64 8, !dbg !15
  %139 = load i64, ptr %138, align 8, !dbg !15
  %140 = and i64 %139, 4294967295, !dbg !15
  %141 = icmp eq i64 %140, 128, !dbg !15
  br i1 %141, label %assert_end76, label %assert_fail75, !dbg !15, !prof !16

assert_fail75:                                    ; preds = %assert_end74
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.42, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !15
  br label %common.ret, !dbg !15

assert_end76:                                     ; preds = %assert_end74
  %142 = getelementptr inbounds nuw i8, ptr %C.handle, i64 40, !dbg !15
  %143 = load i64, ptr %142, align 8, !dbg !15
  %144 = icmp eq i64 %143, 0, !dbg !15
  br i1 %144, label %assert_end78, label %assert_fail77, !dbg !15, !prof !16

assert_fail77:                                    ; preds = %assert_end76
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.43, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !15
  br label %common.ret, !dbg !15

assert_end78:                                     ; preds = %assert_end76
    #dbg_declare(ptr %90, !34, !DIExpression(), !15)
  call void @llvm.assume(i1 true) [ "align"(ptr %90, i64 64) ], !dbg !15
    #dbg_declare(ptr %102, !37, !DIExpression(), !15)
  call void @llvm.assume(i1 true) [ "align"(ptr %102, i64 64) ], !dbg !15
    #dbg_declare(ptr %114, !38, !DIExpression(), !15)
  call void @llvm.assume(i1 true) [ "align"(ptr %114, i64 64) ], !dbg !15
  %145 = tail call fastcc i32 @main_compute_(i32 %dev_id, ptr nonnull %90, ptr nonnull %102, ptr nonnull %114), !dbg !15
  br label %common.ret, !dbg !15
}

; Function Attrs: noinline
define internal fastcc void @__tvm_set_raised_6(ptr %0, i32 range(i32 4, 7) %1, ptr %2, ptr %3, ptr %4, ptr %5, ptr %6, ptr %7) unnamed_addr #1 {
entry:
  %8 = alloca [6 x ptr], align 8
  store ptr %2, ptr %8, align 8
  %9 = getelementptr inbounds nuw i8, ptr %8, i64 8
  store ptr %3, ptr %9, align 8
  %10 = getelementptr inbounds nuw i8, ptr %8, i64 16
  store ptr %4, ptr %10, align 8
  %11 = getelementptr inbounds nuw i8, ptr %8, i64 24
  store ptr %5, ptr %11, align 8
  %12 = getelementptr inbounds nuw i8, ptr %8, i64 32
  store ptr %6, ptr %12, align 8
  %13 = getelementptr inbounds nuw i8, ptr %8, i64 40
  store ptr %7, ptr %13, align 8
  call void @TVMFFIErrorSetRaisedFromCStrParts(ptr %0, ptr nonnull %8, i32 %1)
  ret void
}

declare void @TVMFFIErrorSetRaisedFromCStrParts(ptr, ptr, i32) local_unnamed_addr

; Function Attrs: noinline
define internal fastcc void @__tvm_set_raised_12(ptr %0, i32 range(i32 7, 9) %1, ptr %2, ptr %3, ptr %4, ptr %5, ptr %6, ptr %7) unnamed_addr #1 {
entry:
  %8 = alloca [12 x ptr], align 8
  store ptr %2, ptr %8, align 8
  %9 = getelementptr inbounds nuw i8, ptr %8, i64 8
  store ptr %3, ptr %9, align 8
  %10 = getelementptr inbounds nuw i8, ptr %8, i64 16
  store ptr %4, ptr %10, align 8
  %11 = getelementptr inbounds nuw i8, ptr %8, i64 24
  store ptr %5, ptr %11, align 8
  %12 = getelementptr inbounds nuw i8, ptr %8, i64 32
  store ptr @.str.4, ptr %12, align 8
  %13 = getelementptr inbounds nuw i8, ptr %8, i64 40
  store ptr @.str.5, ptr %13, align 8
  %14 = getelementptr inbounds nuw i8, ptr %8, i64 48
  store ptr %6, ptr %14, align 8
  %15 = getelementptr inbounds nuw i8, ptr %8, i64 56
  store ptr %7, ptr %15, align 8
  %16 = getelementptr inbounds nuw i8, ptr %8, i64 64
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %16, i8 0, i64 32, i1 false)
  call void @TVMFFIErrorSetRaisedFromCStrParts(ptr %0, ptr nonnull %8, i32 %1)
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write)
declare void @llvm.assume(i1 noundef) #2

; Function Attrs: noinline
define internal fastcc range(i32 -1, 1) i32 @main_compute_(i32 %dev_id, ptr noalias readonly align 64 captures(none) %A, ptr noalias readonly align 64 captures(none) %B, ptr noalias writeonly align 64 captures(none) %C) unnamed_addr #3 !dbg !39 {
entry:
    #dbg_value(i32 %dev_id, !43, !DIExpression(), !47)
    #dbg_value(ptr %A, !44, !DIExpression(), !47)
    #dbg_value(ptr %B, !45, !DIExpression(), !47)
    #dbg_value(ptr %C, !46, !DIExpression(), !47)
  %0 = load ptr, ptr @__TVMBackendAllocWorkspace, align 8, !dbg !47, !tbaa !48
  %Y = tail call ptr %0(i32 1, i32 %dev_id, i64 65536, i32 2, i32 32), !dbg !47
    #dbg_declare(ptr %Y, !51, !DIExpression(), !47)
  %1 = icmp eq ptr %Y, null, !dbg !47
  br i1 %1, label %common.ret, label %if_end, !dbg !47, !prof !16

common.ret:                                       ; preds = %for_end_i5, %entry
  %common.ret.op = phi i32 [ -1, %entry ], [ %., %for_end_i5 ]
  ret i32 %common.ret.op, !dbg !47

if_end:                                           ; preds = %entry
    #dbg_declare(ptr %A, !52, !DIExpression(), !47)
  call void @llvm.assume(i1 true) [ "align"(ptr %A, i64 64) ], !dbg !47
    #dbg_declare(ptr %B, !53, !DIExpression(), !47)
  call void @llvm.assume(i1 true) [ "align"(ptr %B, i64 64) ], !dbg !47
    #dbg_declare(ptr %C, !54, !DIExpression(), !47)
  call void @llvm.assume(i1 true) [ "align"(ptr %C, i64 64) ], !dbg !47
    #dbg_value(i32 0, !55, !DIExpression(), !47)
  br label %for_begin_j.preheader, !dbg !47

for_begin_j.preheader:                            ; preds = %if_end, %for_end_j
  %indvars.iv28 = phi i64 [ 0, %if_end ], [ %indvars.iv.next29, %for_end_j ]
    #dbg_value(i64 %indvars.iv28, !55, !DIExpression(), !47)
  %2 = shl nuw nsw i64 %indvars.iv28, 7
    #dbg_value(i32 0, !56, !DIExpression(), !47)
  %.phi.trans.insert = getelementptr inbounds nuw float, ptr %A, i64 %2
  %.pre = load float, ptr %.phi.trans.insert, align 64, !dbg !57, !tbaa !58
  %invariant.gep44 = getelementptr inbounds nuw float, ptr %Y, i64 %2, !dbg !47
  %invariant.gep = getelementptr inbounds nuw float, ptr %A, i64 %2
  br label %for_body_k.peel.next, !dbg !47

for_body_k.peel.next:                             ; preds = %for_end_k, %for_begin_j.preheader
  %indvars.iv23 = phi i64 [ 0, %for_begin_j.preheader ], [ %indvars.iv.next24, %for_end_k ]
    #dbg_value(i64 %indvars.iv23, !56, !DIExpression(), !47)
    #dbg_value(i32 0, !60, !DIExpression(), !47)
  %gep45 = getelementptr inbounds nuw float, ptr %invariant.gep44, i64 %indvars.iv23
    #dbg_value(i64 %2, !61, !DIExpression(), !47)
    #dbg_value(!DIArgList(i64 %indvars.iv23, i64 %2), !62, !DIExpression(DW_OP_LLVM_arg, 0, DW_OP_LLVM_arg, 1, DW_OP_or, DW_OP_stack_value), !47)
    #dbg_value(i64 1, !60, !DIExpression(), !47)
  %3 = getelementptr inbounds nuw float, ptr %B, i64 %indvars.iv23, !dbg !57
  %4 = load float, ptr %3, align 4, !dbg !57, !tbaa !63
  %5 = tail call float @llvm.fmuladd.f32(float %.pre, float %4, float 0.000000e+00), !dbg !57
  %invariant.gep42 = getelementptr inbounds nuw float, ptr %B, i64 %indvars.iv23, !dbg !47
  br label %for_body_k, !dbg !47

for_end_j:                                        ; preds = %for_end_k
  %indvars.iv.next29 = add nuw nsw i64 %indvars.iv28, 1, !dbg !57
    #dbg_value(i64 %indvars.iv.next29, !55, !DIExpression(), !47)
  %exitcond32.not = icmp eq i64 %indvars.iv.next29, 128, !dbg !47
  br i1 %exitcond32.not, label %for_begin_j8.preheader, label %for_begin_j.preheader, !dbg !47, !prof !65

for_body_k:                                       ; preds = %for_body_k.3, %for_body_k.peel.next
  %indvars.iv = phi i64 [ 1, %for_body_k.peel.next ], [ %indvars.iv.next.3, %for_body_k.3 ]
  %6 = phi float [ %5, %for_body_k.peel.next ], [ %18, %for_body_k.3 ]
    #dbg_value(i64 %indvars.iv, !60, !DIExpression(), !47)
    #dbg_value(i64 %2, !61, !DIExpression(), !47)
    #dbg_value(!DIArgList(i64 %indvars.iv23, i64 %2), !62, !DIExpression(DW_OP_LLVM_arg, 0, DW_OP_LLVM_arg, 1, DW_OP_or, DW_OP_stack_value), !47)
  %gep = getelementptr inbounds nuw float, ptr %invariant.gep, i64 %indvars.iv, !dbg !57
  %7 = load float, ptr %gep, align 4, !dbg !57, !tbaa !58
  %.idx = shl nuw nsw i64 %indvars.iv, 9, !dbg !57
  %gep43 = getelementptr inbounds nuw i8, ptr %invariant.gep42, i64 %.idx, !dbg !57
  %8 = load float, ptr %gep43, align 4, !dbg !57, !tbaa !63
  %9 = tail call float @llvm.fmuladd.f32(float %7, float %8, float %6), !dbg !57
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1, !dbg !57
    #dbg_value(i64 %indvars.iv.next, !60, !DIExpression(), !47)
  %gep.1 = getelementptr inbounds nuw float, ptr %invariant.gep, i64 %indvars.iv.next, !dbg !57
  %10 = load float, ptr %gep.1, align 8, !dbg !57, !tbaa !58
  %.idx.1 = shl nuw nsw i64 %indvars.iv.next, 9, !dbg !57
  %gep43.1 = getelementptr inbounds nuw i8, ptr %invariant.gep42, i64 %.idx.1, !dbg !57
  %11 = load float, ptr %gep43.1, align 4, !dbg !57, !tbaa !63
  %12 = tail call float @llvm.fmuladd.f32(float %10, float %11, float %9), !dbg !57
  %indvars.iv.next.1 = add nuw nsw i64 %indvars.iv, 2, !dbg !57
    #dbg_value(i64 %indvars.iv.next.1, !60, !DIExpression(), !47)
  %gep.2 = getelementptr inbounds nuw float, ptr %invariant.gep, i64 %indvars.iv.next.1, !dbg !57
  %13 = load float, ptr %gep.2, align 4, !dbg !57, !tbaa !58
  %.idx.2 = shl nuw nsw i64 %indvars.iv.next.1, 9, !dbg !57
  %gep43.2 = getelementptr inbounds nuw i8, ptr %invariant.gep42, i64 %.idx.2, !dbg !57
  %14 = load float, ptr %gep43.2, align 4, !dbg !57, !tbaa !63
  %15 = tail call float @llvm.fmuladd.f32(float %13, float %14, float %12), !dbg !57
  %indvars.iv.next.2 = add nuw nsw i64 %indvars.iv, 3, !dbg !57
    #dbg_value(i64 %indvars.iv.next.2, !60, !DIExpression(), !47)
  %exitcond.not.2 = icmp eq i64 %indvars.iv.next.2, 128, !dbg !47
  br i1 %exitcond.not.2, label %for_end_k, label %for_body_k.3, !dbg !47, !prof !65, !llvm.loop !66

for_body_k.3:                                     ; preds = %for_body_k
    #dbg_value(i64 %indvars.iv.next.2, !60, !DIExpression(), !47)
    #dbg_value(i64 %2, !61, !DIExpression(), !47)
    #dbg_value(!DIArgList(i64 %indvars.iv23, i64 %2), !62, !DIExpression(DW_OP_LLVM_arg, 0, DW_OP_LLVM_arg, 1, DW_OP_or, DW_OP_stack_value), !47)
  %gep.3 = getelementptr inbounds nuw float, ptr %invariant.gep, i64 %indvars.iv.next.2, !dbg !57
  %16 = load float, ptr %gep.3, align 16, !dbg !57, !tbaa !58
  %.idx.3 = shl nuw nsw i64 %indvars.iv.next.2, 9, !dbg !57
  %gep43.3 = getelementptr inbounds nuw i8, ptr %invariant.gep42, i64 %.idx.3, !dbg !57
  %17 = load float, ptr %gep43.3, align 4, !dbg !57, !tbaa !63
  %18 = tail call float @llvm.fmuladd.f32(float %16, float %17, float %15), !dbg !57
  %indvars.iv.next.3 = add nuw nsw i64 %indvars.iv, 4, !dbg !57
    #dbg_value(i64 %indvars.iv.next.3, !60, !DIExpression(), !47)
  br label %for_body_k, !dbg !47

for_end_k:                                        ; preds = %for_body_k
  store float %15, ptr %gep45, align 4, !dbg !47, !tbaa !69
  %indvars.iv.next24 = add nuw nsw i64 %indvars.iv23, 1, !dbg !57
    #dbg_value(i64 %indvars.iv.next24, !56, !DIExpression(), !47)
  %exitcond27.not = icmp eq i64 %indvars.iv.next24, 128, !dbg !47
  br i1 %exitcond27.not, label %for_end_j, label %for_body_k.peel.next, !dbg !47, !prof !65

for_begin_j8.preheader:                           ; preds = %for_end_j, %for_begin_j8.preheader
  %indvars.iv38 = phi i64 [ %indvars.iv.next39, %for_begin_j8.preheader ], [ 0, %for_end_j ]
    #dbg_value(i64 %indvars.iv38, !55, !DIExpression(), !47)
    #dbg_value(i32 0, !56, !DIExpression(), !47)
  %19 = shl nuw nsw i64 %indvars.iv38, 7
  %20 = getelementptr inbounds nuw float, ptr %Y, i64 %19, !dbg !71
  %21 = getelementptr inbounds nuw i8, ptr %20, i64 16, !dbg !71
  %wide.load = load <4 x float>, ptr %20, align 4, !dbg !71, !tbaa !69
  %wide.load46 = load <4 x float>, ptr %21, align 4, !dbg !71, !tbaa !69
  %22 = fcmp ogt <4 x float> %wide.load, zeroinitializer, !dbg !71
  %23 = fcmp ogt <4 x float> %wide.load46, zeroinitializer, !dbg !71
  %24 = select <4 x i1> %22, <4 x float> %wide.load, <4 x float> zeroinitializer, !dbg !71
  %25 = select <4 x i1> %23, <4 x float> %wide.load46, <4 x float> zeroinitializer, !dbg !71
  %26 = getelementptr inbounds nuw float, ptr %C, i64 %19, !dbg !71
  %27 = getelementptr inbounds nuw i8, ptr %26, i64 16, !dbg !71
  store <4 x float> %24, ptr %26, align 64, !dbg !71, !tbaa !72
  store <4 x float> %25, ptr %27, align 16, !dbg !71, !tbaa !72
  %28 = or disjoint i64 %19, 8, !dbg !47
  %29 = getelementptr inbounds nuw float, ptr %Y, i64 %28, !dbg !71
  %30 = getelementptr inbounds nuw i8, ptr %29, i64 16, !dbg !71
  %wide.load.1 = load <4 x float>, ptr %29, align 4, !dbg !71, !tbaa !69
  %wide.load46.1 = load <4 x float>, ptr %30, align 4, !dbg !71, !tbaa !69
  %31 = fcmp ogt <4 x float> %wide.load.1, zeroinitializer, !dbg !71
  %32 = fcmp ogt <4 x float> %wide.load46.1, zeroinitializer, !dbg !71
  %33 = select <4 x i1> %31, <4 x float> %wide.load.1, <4 x float> zeroinitializer, !dbg !71
  %34 = select <4 x i1> %32, <4 x float> %wide.load46.1, <4 x float> zeroinitializer, !dbg !71
  %35 = getelementptr inbounds nuw float, ptr %C, i64 %28, !dbg !71
  %36 = getelementptr inbounds nuw i8, ptr %35, i64 16, !dbg !71
  store <4 x float> %33, ptr %35, align 32, !dbg !71, !tbaa !72
  store <4 x float> %34, ptr %36, align 16, !dbg !71, !tbaa !72
  %37 = or disjoint i64 %19, 16, !dbg !47
  %38 = getelementptr inbounds nuw float, ptr %Y, i64 %37, !dbg !71
  %39 = getelementptr inbounds nuw i8, ptr %38, i64 16, !dbg !71
  %wide.load.2 = load <4 x float>, ptr %38, align 4, !dbg !71, !tbaa !69
  %wide.load46.2 = load <4 x float>, ptr %39, align 4, !dbg !71, !tbaa !69
  %40 = fcmp ogt <4 x float> %wide.load.2, zeroinitializer, !dbg !71
  %41 = fcmp ogt <4 x float> %wide.load46.2, zeroinitializer, !dbg !71
  %42 = select <4 x i1> %40, <4 x float> %wide.load.2, <4 x float> zeroinitializer, !dbg !71
  %43 = select <4 x i1> %41, <4 x float> %wide.load46.2, <4 x float> zeroinitializer, !dbg !71
  %44 = getelementptr inbounds nuw float, ptr %C, i64 %37, !dbg !71
  %45 = getelementptr inbounds nuw i8, ptr %44, i64 16, !dbg !71
  store <4 x float> %42, ptr %44, align 64, !dbg !71, !tbaa !72
  store <4 x float> %43, ptr %45, align 16, !dbg !71, !tbaa !72
  %46 = or disjoint i64 %19, 24, !dbg !47
  %47 = getelementptr inbounds nuw float, ptr %Y, i64 %46, !dbg !71
  %48 = getelementptr inbounds nuw i8, ptr %47, i64 16, !dbg !71
  %wide.load.3 = load <4 x float>, ptr %47, align 4, !dbg !71, !tbaa !69
  %wide.load46.3 = load <4 x float>, ptr %48, align 4, !dbg !71, !tbaa !69
  %49 = fcmp ogt <4 x float> %wide.load.3, zeroinitializer, !dbg !71
  %50 = fcmp ogt <4 x float> %wide.load46.3, zeroinitializer, !dbg !71
  %51 = select <4 x i1> %49, <4 x float> %wide.load.3, <4 x float> zeroinitializer, !dbg !71
  %52 = select <4 x i1> %50, <4 x float> %wide.load46.3, <4 x float> zeroinitializer, !dbg !71
  %53 = getelementptr inbounds nuw float, ptr %C, i64 %46, !dbg !71
  %54 = getelementptr inbounds nuw i8, ptr %53, i64 16, !dbg !71
  store <4 x float> %51, ptr %53, align 32, !dbg !71, !tbaa !72
  store <4 x float> %52, ptr %54, align 16, !dbg !71, !tbaa !72
  %55 = or disjoint i64 %19, 32, !dbg !47
  %56 = getelementptr inbounds nuw float, ptr %Y, i64 %55, !dbg !71
  %57 = getelementptr inbounds nuw i8, ptr %56, i64 16, !dbg !71
  %wide.load.4 = load <4 x float>, ptr %56, align 4, !dbg !71, !tbaa !69
  %wide.load46.4 = load <4 x float>, ptr %57, align 4, !dbg !71, !tbaa !69
  %58 = fcmp ogt <4 x float> %wide.load.4, zeroinitializer, !dbg !71
  %59 = fcmp ogt <4 x float> %wide.load46.4, zeroinitializer, !dbg !71
  %60 = select <4 x i1> %58, <4 x float> %wide.load.4, <4 x float> zeroinitializer, !dbg !71
  %61 = select <4 x i1> %59, <4 x float> %wide.load46.4, <4 x float> zeroinitializer, !dbg !71
  %62 = getelementptr inbounds nuw float, ptr %C, i64 %55, !dbg !71
  %63 = getelementptr inbounds nuw i8, ptr %62, i64 16, !dbg !71
  store <4 x float> %60, ptr %62, align 64, !dbg !71, !tbaa !72
  store <4 x float> %61, ptr %63, align 16, !dbg !71, !tbaa !72
  %64 = or disjoint i64 %19, 40, !dbg !47
  %65 = getelementptr inbounds nuw float, ptr %Y, i64 %64, !dbg !71
  %66 = getelementptr inbounds nuw i8, ptr %65, i64 16, !dbg !71
  %wide.load.5 = load <4 x float>, ptr %65, align 4, !dbg !71, !tbaa !69
  %wide.load46.5 = load <4 x float>, ptr %66, align 4, !dbg !71, !tbaa !69
  %67 = fcmp ogt <4 x float> %wide.load.5, zeroinitializer, !dbg !71
  %68 = fcmp ogt <4 x float> %wide.load46.5, zeroinitializer, !dbg !71
  %69 = select <4 x i1> %67, <4 x float> %wide.load.5, <4 x float> zeroinitializer, !dbg !71
  %70 = select <4 x i1> %68, <4 x float> %wide.load46.5, <4 x float> zeroinitializer, !dbg !71
  %71 = getelementptr inbounds nuw float, ptr %C, i64 %64, !dbg !71
  %72 = getelementptr inbounds nuw i8, ptr %71, i64 16, !dbg !71
  store <4 x float> %69, ptr %71, align 32, !dbg !71, !tbaa !72
  store <4 x float> %70, ptr %72, align 16, !dbg !71, !tbaa !72
  %73 = or disjoint i64 %19, 48, !dbg !47
  %74 = getelementptr inbounds nuw float, ptr %Y, i64 %73, !dbg !71
  %75 = getelementptr inbounds nuw i8, ptr %74, i64 16, !dbg !71
  %wide.load.6 = load <4 x float>, ptr %74, align 4, !dbg !71, !tbaa !69
  %wide.load46.6 = load <4 x float>, ptr %75, align 4, !dbg !71, !tbaa !69
  %76 = fcmp ogt <4 x float> %wide.load.6, zeroinitializer, !dbg !71
  %77 = fcmp ogt <4 x float> %wide.load46.6, zeroinitializer, !dbg !71
  %78 = select <4 x i1> %76, <4 x float> %wide.load.6, <4 x float> zeroinitializer, !dbg !71
  %79 = select <4 x i1> %77, <4 x float> %wide.load46.6, <4 x float> zeroinitializer, !dbg !71
  %80 = getelementptr inbounds nuw float, ptr %C, i64 %73, !dbg !71
  %81 = getelementptr inbounds nuw i8, ptr %80, i64 16, !dbg !71
  store <4 x float> %78, ptr %80, align 64, !dbg !71, !tbaa !72
  store <4 x float> %79, ptr %81, align 16, !dbg !71, !tbaa !72
  %82 = or disjoint i64 %19, 56, !dbg !47
  %83 = getelementptr inbounds nuw float, ptr %Y, i64 %82, !dbg !71
  %84 = getelementptr inbounds nuw i8, ptr %83, i64 16, !dbg !71
  %wide.load.7 = load <4 x float>, ptr %83, align 4, !dbg !71, !tbaa !69
  %wide.load46.7 = load <4 x float>, ptr %84, align 4, !dbg !71, !tbaa !69
  %85 = fcmp ogt <4 x float> %wide.load.7, zeroinitializer, !dbg !71
  %86 = fcmp ogt <4 x float> %wide.load46.7, zeroinitializer, !dbg !71
  %87 = select <4 x i1> %85, <4 x float> %wide.load.7, <4 x float> zeroinitializer, !dbg !71
  %88 = select <4 x i1> %86, <4 x float> %wide.load46.7, <4 x float> zeroinitializer, !dbg !71
  %89 = getelementptr inbounds nuw float, ptr %C, i64 %82, !dbg !71
  %90 = getelementptr inbounds nuw i8, ptr %89, i64 16, !dbg !71
  store <4 x float> %87, ptr %89, align 32, !dbg !71, !tbaa !72
  store <4 x float> %88, ptr %90, align 16, !dbg !71, !tbaa !72
  %91 = or disjoint i64 %19, 64, !dbg !47
  %92 = getelementptr inbounds nuw float, ptr %Y, i64 %91, !dbg !71
  %93 = getelementptr inbounds nuw i8, ptr %92, i64 16, !dbg !71
  %wide.load.8 = load <4 x float>, ptr %92, align 4, !dbg !71, !tbaa !69
  %wide.load46.8 = load <4 x float>, ptr %93, align 4, !dbg !71, !tbaa !69
  %94 = fcmp ogt <4 x float> %wide.load.8, zeroinitializer, !dbg !71
  %95 = fcmp ogt <4 x float> %wide.load46.8, zeroinitializer, !dbg !71
  %96 = select <4 x i1> %94, <4 x float> %wide.load.8, <4 x float> zeroinitializer, !dbg !71
  %97 = select <4 x i1> %95, <4 x float> %wide.load46.8, <4 x float> zeroinitializer, !dbg !71
  %98 = getelementptr inbounds nuw float, ptr %C, i64 %91, !dbg !71
  %99 = getelementptr inbounds nuw i8, ptr %98, i64 16, !dbg !71
  store <4 x float> %96, ptr %98, align 64, !dbg !71, !tbaa !72
  store <4 x float> %97, ptr %99, align 16, !dbg !71, !tbaa !72
  %100 = or disjoint i64 %19, 72, !dbg !47
  %101 = getelementptr inbounds nuw float, ptr %Y, i64 %100, !dbg !71
  %102 = getelementptr inbounds nuw i8, ptr %101, i64 16, !dbg !71
  %wide.load.9 = load <4 x float>, ptr %101, align 4, !dbg !71, !tbaa !69
  %wide.load46.9 = load <4 x float>, ptr %102, align 4, !dbg !71, !tbaa !69
  %103 = fcmp ogt <4 x float> %wide.load.9, zeroinitializer, !dbg !71
  %104 = fcmp ogt <4 x float> %wide.load46.9, zeroinitializer, !dbg !71
  %105 = select <4 x i1> %103, <4 x float> %wide.load.9, <4 x float> zeroinitializer, !dbg !71
  %106 = select <4 x i1> %104, <4 x float> %wide.load46.9, <4 x float> zeroinitializer, !dbg !71
  %107 = getelementptr inbounds nuw float, ptr %C, i64 %100, !dbg !71
  %108 = getelementptr inbounds nuw i8, ptr %107, i64 16, !dbg !71
  store <4 x float> %105, ptr %107, align 32, !dbg !71, !tbaa !72
  store <4 x float> %106, ptr %108, align 16, !dbg !71, !tbaa !72
  %109 = or disjoint i64 %19, 80, !dbg !47
  %110 = getelementptr inbounds nuw float, ptr %Y, i64 %109, !dbg !71
  %111 = getelementptr inbounds nuw i8, ptr %110, i64 16, !dbg !71
  %wide.load.10 = load <4 x float>, ptr %110, align 4, !dbg !71, !tbaa !69
  %wide.load46.10 = load <4 x float>, ptr %111, align 4, !dbg !71, !tbaa !69
  %112 = fcmp ogt <4 x float> %wide.load.10, zeroinitializer, !dbg !71
  %113 = fcmp ogt <4 x float> %wide.load46.10, zeroinitializer, !dbg !71
  %114 = select <4 x i1> %112, <4 x float> %wide.load.10, <4 x float> zeroinitializer, !dbg !71
  %115 = select <4 x i1> %113, <4 x float> %wide.load46.10, <4 x float> zeroinitializer, !dbg !71
  %116 = getelementptr inbounds nuw float, ptr %C, i64 %109, !dbg !71
  %117 = getelementptr inbounds nuw i8, ptr %116, i64 16, !dbg !71
  store <4 x float> %114, ptr %116, align 64, !dbg !71, !tbaa !72
  store <4 x float> %115, ptr %117, align 16, !dbg !71, !tbaa !72
  %118 = or disjoint i64 %19, 88, !dbg !47
  %119 = getelementptr inbounds nuw float, ptr %Y, i64 %118, !dbg !71
  %120 = getelementptr inbounds nuw i8, ptr %119, i64 16, !dbg !71
  %wide.load.11 = load <4 x float>, ptr %119, align 4, !dbg !71, !tbaa !69
  %wide.load46.11 = load <4 x float>, ptr %120, align 4, !dbg !71, !tbaa !69
  %121 = fcmp ogt <4 x float> %wide.load.11, zeroinitializer, !dbg !71
  %122 = fcmp ogt <4 x float> %wide.load46.11, zeroinitializer, !dbg !71
  %123 = select <4 x i1> %121, <4 x float> %wide.load.11, <4 x float> zeroinitializer, !dbg !71
  %124 = select <4 x i1> %122, <4 x float> %wide.load46.11, <4 x float> zeroinitializer, !dbg !71
  %125 = getelementptr inbounds nuw float, ptr %C, i64 %118, !dbg !71
  %126 = getelementptr inbounds nuw i8, ptr %125, i64 16, !dbg !71
  store <4 x float> %123, ptr %125, align 32, !dbg !71, !tbaa !72
  store <4 x float> %124, ptr %126, align 16, !dbg !71, !tbaa !72
  %127 = or disjoint i64 %19, 96, !dbg !47
  %128 = getelementptr inbounds nuw float, ptr %Y, i64 %127, !dbg !71
  %129 = getelementptr inbounds nuw i8, ptr %128, i64 16, !dbg !71
  %wide.load.12 = load <4 x float>, ptr %128, align 4, !dbg !71, !tbaa !69
  %wide.load46.12 = load <4 x float>, ptr %129, align 4, !dbg !71, !tbaa !69
  %130 = fcmp ogt <4 x float> %wide.load.12, zeroinitializer, !dbg !71
  %131 = fcmp ogt <4 x float> %wide.load46.12, zeroinitializer, !dbg !71
  %132 = select <4 x i1> %130, <4 x float> %wide.load.12, <4 x float> zeroinitializer, !dbg !71
  %133 = select <4 x i1> %131, <4 x float> %wide.load46.12, <4 x float> zeroinitializer, !dbg !71
  %134 = getelementptr inbounds nuw float, ptr %C, i64 %127, !dbg !71
  %135 = getelementptr inbounds nuw i8, ptr %134, i64 16, !dbg !71
  store <4 x float> %132, ptr %134, align 64, !dbg !71, !tbaa !72
  store <4 x float> %133, ptr %135, align 16, !dbg !71, !tbaa !72
  %136 = or disjoint i64 %19, 104, !dbg !47
  %137 = getelementptr inbounds nuw float, ptr %Y, i64 %136, !dbg !71
  %138 = getelementptr inbounds nuw i8, ptr %137, i64 16, !dbg !71
  %wide.load.13 = load <4 x float>, ptr %137, align 4, !dbg !71, !tbaa !69
  %wide.load46.13 = load <4 x float>, ptr %138, align 4, !dbg !71, !tbaa !69
  %139 = fcmp ogt <4 x float> %wide.load.13, zeroinitializer, !dbg !71
  %140 = fcmp ogt <4 x float> %wide.load46.13, zeroinitializer, !dbg !71
  %141 = select <4 x i1> %139, <4 x float> %wide.load.13, <4 x float> zeroinitializer, !dbg !71
  %142 = select <4 x i1> %140, <4 x float> %wide.load46.13, <4 x float> zeroinitializer, !dbg !71
  %143 = getelementptr inbounds nuw float, ptr %C, i64 %136, !dbg !71
  %144 = getelementptr inbounds nuw i8, ptr %143, i64 16, !dbg !71
  store <4 x float> %141, ptr %143, align 32, !dbg !71, !tbaa !72
  store <4 x float> %142, ptr %144, align 16, !dbg !71, !tbaa !72
  %145 = or disjoint i64 %19, 112, !dbg !47
  %146 = getelementptr inbounds nuw float, ptr %Y, i64 %145, !dbg !71
  %147 = getelementptr inbounds nuw i8, ptr %146, i64 16, !dbg !71
  %wide.load.14 = load <4 x float>, ptr %146, align 4, !dbg !71, !tbaa !69
  %wide.load46.14 = load <4 x float>, ptr %147, align 4, !dbg !71, !tbaa !69
  %148 = fcmp ogt <4 x float> %wide.load.14, zeroinitializer, !dbg !71
  %149 = fcmp ogt <4 x float> %wide.load46.14, zeroinitializer, !dbg !71
  %150 = select <4 x i1> %148, <4 x float> %wide.load.14, <4 x float> zeroinitializer, !dbg !71
  %151 = select <4 x i1> %149, <4 x float> %wide.load46.14, <4 x float> zeroinitializer, !dbg !71
  %152 = getelementptr inbounds nuw float, ptr %C, i64 %145, !dbg !71
  %153 = getelementptr inbounds nuw i8, ptr %152, i64 16, !dbg !71
  store <4 x float> %150, ptr %152, align 64, !dbg !71, !tbaa !72
  store <4 x float> %151, ptr %153, align 16, !dbg !71, !tbaa !72
  %154 = or disjoint i64 %19, 120, !dbg !47
  %155 = getelementptr inbounds nuw float, ptr %Y, i64 %154, !dbg !71
  %156 = getelementptr inbounds nuw i8, ptr %155, i64 16, !dbg !71
  %wide.load.15 = load <4 x float>, ptr %155, align 4, !dbg !71, !tbaa !69
  %wide.load46.15 = load <4 x float>, ptr %156, align 4, !dbg !71, !tbaa !69
  %157 = fcmp ogt <4 x float> %wide.load.15, zeroinitializer, !dbg !71
  %158 = fcmp ogt <4 x float> %wide.load46.15, zeroinitializer, !dbg !71
  %159 = select <4 x i1> %157, <4 x float> %wide.load.15, <4 x float> zeroinitializer, !dbg !71
  %160 = select <4 x i1> %158, <4 x float> %wide.load46.15, <4 x float> zeroinitializer, !dbg !71
  %161 = getelementptr inbounds nuw float, ptr %C, i64 %154, !dbg !71
  %162 = getelementptr inbounds nuw i8, ptr %161, i64 16, !dbg !71
  store <4 x float> %159, ptr %161, align 32, !dbg !71, !tbaa !72
  store <4 x float> %160, ptr %162, align 16, !dbg !71, !tbaa !72
  %indvars.iv.next39 = add nuw nsw i64 %indvars.iv38, 1, !dbg !71
    #dbg_value(i64 %indvars.iv.next39, !55, !DIExpression(), !47)
  %exitcond41.not = icmp eq i64 %indvars.iv.next39, 128, !dbg !47
  br i1 %exitcond41.not, label %for_end_i5, label %for_begin_j8.preheader, !dbg !47, !prof !65

for_end_i5:                                       ; preds = %for_begin_j8.preheader
  %163 = load ptr, ptr @__TVMBackendFreeWorkspace, align 8, !dbg !47, !tbaa !48
  %164 = tail call i32 %163(i32 1, i32 %dev_id, ptr nonnull %Y), !dbg !47
  %.not = icmp ne i32 %164, 0, !dbg !47
  %. = sext i1 %.not to i32, !dbg !47
  br label %common.ret, !dbg !47
}

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fmuladd.f32(float, float, float) #4

; Function Attrs: nofree nosync nounwind memory(none)
define weak dso_local half @__truncsfhf2(float %a0) local_unnamed_addr #5 section ".text.tvm.fp16.conv" {
b0:
  %v0 = bitcast float %a0 to i32
  %0 = tail call float @llvm.fabs.f32(float %a0)
  %v1 = bitcast float %0 to i32
  %v2 = add nsw i32 %v1, -947912704
  %v3 = add nsw i32 %v1, -1199570944
  %v4 = icmp ult i32 %v2, %v3
  br i1 %v4, label %b1, label %b5

b1:                                               ; preds = %b0
  %v5 = lshr i32 %v0, 13
  %v7 = add nsw i32 %v5, -114688
  %v8 = and i32 %v0, 8191
  %v9 = icmp samesign ugt i32 %v8, 4096
  br i1 %v9, label %b2, label %b3

b2:                                               ; preds = %b1
  %v10 = add nsw i32 %v5, -114687
  br label %b13

b3:                                               ; preds = %b1
  %v11 = icmp eq i32 %v8, 4096
  br i1 %v11, label %b4, label %b13

b4:                                               ; preds = %b3
  %v13 = and i32 %v5, 1
  %v14 = add nsw i32 %v7, %v13
  br label %b13

b5:                                               ; preds = %b0
  %v15 = icmp samesign ugt i32 %v1, 2139095040
  br i1 %v15, label %b6, label %b7

b6:                                               ; preds = %b5
  %v16 = lshr i32 %v0, 13
  %v17 = and i32 %v16, 511
  %v18 = or disjoint i32 %v17, 32256
  br label %b13

b7:                                               ; preds = %b5
  %v19 = icmp samesign ugt i32 %v1, 1199570943
  br i1 %v19, label %b13, label %b8

b8:                                               ; preds = %b7
  %v20 = icmp samesign ult i32 %v1, 754974720
  br i1 %v20, label %b13, label %b9

b9:                                               ; preds = %b8
  %v21 = lshr i32 %v1, 23
  %v22 = sub nsw i32 113, %v21
  %v23 = and i32 %v0, 8388607
  %v24 = or disjoint i32 %v23, 8388608
  %v25 = add nsw i32 %v21, -81
  %v26 = shl i32 %v24, %v25
  %v27 = icmp ne i32 %v26, 0
  %v28 = lshr i32 %v24, %v22
  %v29 = zext i1 %v27 to i32
  %v30 = lshr i32 %v28, 13
  %v31 = and i32 %v28, 8191
  %v32 = or i32 %v31, %v29
  %v33 = icmp samesign ugt i32 %v32, 4096
  br i1 %v33, label %b10, label %b11

b10:                                              ; preds = %b9
  %v34 = add nuw nsw i32 %v30, 1
  br label %b13

b11:                                              ; preds = %b9
  %v35 = icmp eq i32 %v32, 4096
  br i1 %v35, label %b12, label %b13

b12:                                              ; preds = %b11
  %v36 = and i32 %v30, 1
  %v37 = add nuw nsw i32 %v36, %v30
  br label %b13

b13:                                              ; preds = %b12, %b11, %b10, %b8, %b7, %b6, %b4, %b3, %b2
  %v38 = phi i32 [ %v18, %b6 ], [ %v10, %b2 ], [ %v14, %b4 ], [ %v7, %b3 ], [ 31744, %b7 ], [ 0, %b8 ], [ %v34, %b10 ], [ %v37, %b12 ], [ %v30, %b11 ]
  %v39 = lshr i32 %v0, 16
  %v40 = and i32 %v39, 32768
  %v41 = or i32 %v38, %v40
  %vlast = trunc i32 %v41 to i16
  %vres = bitcast i16 %vlast to half
  ret half %vres
}

; Function Attrs: nofree nosync nounwind memory(none)
define weak dso_local float @__extendhfsf2(half %a0) local_unnamed_addr #5 section ".text.tvm.fp16.conv" {
b0:
  %0 = tail call half @llvm.fabs.f16(half %a0)
  %v1 = bitcast half %0 to i16
  %v2 = zext nneg i16 %v1 to i32
  %v3 = add nsw i16 %v1, -1024
  %v4 = icmp ult i16 %v3, 30720
  br i1 %v4, label %b1, label %b2

b1:                                               ; preds = %b0
  %v5 = shl nuw nsw i32 %v2, 13
  %v6 = add nuw nsw i32 %v5, 939524096
  br label %b6

b2:                                               ; preds = %b0
  %v7 = icmp samesign ugt i16 %v1, 31743
  br i1 %v7, label %b3, label %b4

b3:                                               ; preds = %b2
  %v8 = shl nuw nsw i32 %v2, 13
  %v9 = or i32 %v8, 2139095040
  br label %b6

b4:                                               ; preds = %b2
  %v10 = icmp eq i16 %v1, 0
  br i1 %v10, label %b6, label %b5

b5:                                               ; preds = %b4
  %v11 = icmp samesign ult i16 %v1, 256
  %v12 = lshr i32 %v2, 8
  %v13 = select i1 %v11, i32 %v2, i32 %v12
  %v14 = select i1 %v11, i32 32, i32 24
  %v15 = icmp samesign ult i32 %v13, 16
  %v16 = lshr i32 %v13, 4
  %v17 = add nsw i32 %v14, -4
  %v18 = select i1 %v15, i32 %v13, i32 %v16
  %v19 = select i1 %v15, i32 %v14, i32 %v17
  %v20 = icmp samesign ult i32 %v18, 4
  %v21 = lshr i32 %v18, 2
  %v22 = add nsw i32 %v19, -2
  %v23 = select i1 %v20, i32 %v18, i32 %v21
  %v24 = select i1 %v20, i32 %v19, i32 %v22
  %v25 = icmp samesign ult i32 %v23, 2
  %v26 = sub nsw i32 0, %v23
  %v27 = select i1 %v25, i32 %v26, i32 -2
  %v28 = add nsw i32 %v27, %v24
  %v29 = add nsw i32 %v28, -8
  %v30 = shl i32 %v2, %v29
  %v31 = xor i32 %v30, 8388608
  %v32 = shl i32 %v28, 23
  %v33 = sub i32 1124073472, %v32
  %v34 = or i32 %v31, %v33
  br label %b6

b6:                                               ; preds = %b5, %b4, %b3, %b1
  %v35 = phi i32 [ %v6, %b1 ], [ %v9, %b3 ], [ %v34, %b5 ], [ 0, %b4 ]
  %vinp = bitcast half %a0 to i16
  %v36 = and i16 %vinp, -32768
  %v37 = zext i16 %v36 to i32
  %v38 = shl nuw i32 %v37, 16
  %v39 = or i32 %v35, %v38
  %v40 = bitcast i32 %v39 to float
  ret float %v40
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fabs.f32(float) #6

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare half @llvm.fabs.f16(half) #6

; Function Attrs: nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr writeonly captures(none), i8, i64, i1 immarg) #7

attributes #0 = { "target-cpu"="generic" }
attributes #1 = { noinline }
attributes #2 = { mustprogress nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write) }
attributes #3 = { noinline "target-cpu"="generic" }
attributes #4 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #5 = { nofree nosync nounwind memory(none) "target-cpu"="generic" "target-features" }
attributes #6 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #7 = { nocallback nofree nounwind willreturn memory(argmem: write) }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "TVM", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "IRModule.CodeGenLLVM", directory: ".")
!2 = !{i32 2, !"tvm_target", !"{\22kind\22:\22llvm\22,\22mtriple\22:\22x86_64-conda-linux-gnu\22}"}
!3 = !{i32 4, !"Debug Info Version", i32 3}
!4 = !{i32 4, !"Dwarf Version", i32 4}
!5 = distinct !DISubprogram(name: "__tvm_ffi_main", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !10)
!6 = !DISubroutineType(types: !7)
!7 = !{!8, !9, !9, !8, !9}
!8 = !DIBasicType(name: "int32", size: 32, encoding: DW_ATE_signed)
!9 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null)
!10 = !{!11, !12, !13, !14}
!11 = !DILocalVariable(name: "self_handle", arg: 1, scope: !5, file: !1, type: !9)
!12 = !DILocalVariable(name: "args", arg: 2, scope: !5, file: !1, type: !9)
!13 = !DILocalVariable(name: "num_args", arg: 3, scope: !5, file: !1, type: !8)
!14 = !DILocalVariable(name: "result", arg: 4, scope: !5, file: !1, type: !9)
!15 = !DILocation(line: 0, scope: !5)
!16 = !{!"branch_weights", i32 1048576, i32 1}
!17 = !{!"branch_weights", i32 1, i32 1048576}
!18 = !DILocalVariable(name: "A.type_index", scope: !5, file: !1, type: !8)
!19 = !{!"branch_weights", i32 1, i32 349525, i32 349525, i32 349525}
!20 = !DILocalVariable(name: "A.handle", scope: !5, file: !1, type: !9)
!21 = !DILocalVariable(name: "B.type_index", scope: !5, file: !1, type: !8)
!22 = !DILocalVariable(name: "B.handle", scope: !5, file: !1, type: !9)
!23 = !DILocalVariable(name: "C.type_index", scope: !5, file: !1, type: !8)
!24 = !DILocalVariable(name: "C.handle", scope: !5, file: !1, type: !9)
!25 = !DILocalVariable(name: "main.A_shape", scope: !5, file: !1, type: !26)
!26 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !27)
!27 = !DIBasicType(name: "int64", size: 64, encoding: DW_ATE_signed)
!28 = !DILocalVariable(name: "main.A_strides", scope: !5, file: !1, type: !26)
!29 = !DILocalVariable(name: "dev_id", scope: !5, file: !1, type: !8)
!30 = !DILocalVariable(name: "main.B_shape", scope: !5, file: !1, type: !26)
!31 = !DILocalVariable(name: "main.B_strides", scope: !5, file: !1, type: !26)
!32 = !DILocalVariable(name: "main.C_shape", scope: !5, file: !1, type: !26)
!33 = !DILocalVariable(name: "main.C_strides", scope: !5, file: !1, type: !26)
!34 = !DILocalVariable(name: "A", scope: !5, file: !1, type: !35)
!35 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !36)
!36 = !DIBasicType(name: "float32", size: 32, encoding: DW_ATE_float)
!37 = !DILocalVariable(name: "B", scope: !5, file: !1, type: !35)
!38 = !DILocalVariable(name: "C", scope: !5, file: !1, type: !35)
!39 = distinct !DISubprogram(name: "main_compute_", scope: !1, file: !1, type: !40, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !42)
!40 = !DISubroutineType(types: !41)
!41 = !{!8, !8, !35, !35, !35}
!42 = !{!43, !44, !45, !46}
!43 = !DILocalVariable(name: "dev_id", arg: 1, scope: !39, file: !1, type: !8)
!44 = !DILocalVariable(name: "A", arg: 2, scope: !39, file: !1, type: !35)
!45 = !DILocalVariable(name: "B", arg: 3, scope: !39, file: !1, type: !35)
!46 = !DILocalVariable(name: "C", arg: 4, scope: !39, file: !1, type: !35)
!47 = !DILocation(line: 0, scope: !39)
!48 = !{!49, !49, i64 0}
!49 = !{!"ctx_ptr", !50, i64 0}
!50 = !{!"tvm-tbaa"}
!51 = !DILocalVariable(name: "Y", scope: !39, file: !1, type: !35)
!52 = !DILocalVariable(name: "A", scope: !39, file: !1, type: !35)
!53 = !DILocalVariable(name: "B", scope: !39, file: !1, type: !35)
!54 = !DILocalVariable(name: "C", scope: !39, file: !1, type: !35)
!55 = !DILocalVariable(name: "i", scope: !39, file: !1, type: !8)
!56 = !DILocalVariable(name: "j", scope: !39, file: !1, type: !8)
!57 = !DILocation(line: 20, column: 21, scope: !39)
!58 = !{!59, !59, i64 0}
!59 = !{!"0x5c7d453fc230", !50, i64 0}
!60 = !DILocalVariable(name: "k", scope: !39, file: !1, type: !8)
!61 = !DILocalVariable(name: "cse_v1", scope: !39, file: !1, type: !8)
!62 = !DILocalVariable(name: "cse_v2", scope: !39, file: !1, type: !8)
!63 = !{!64, !64, i64 0}
!64 = !{!"0x5c7d453fc800", !50, i64 0}
!65 = !{!"branch_weights", i32 1, i32 1048575}
!66 = distinct !{!66, !67, !68}
!67 = !{!"llvm.loop.peeled.count", i32 1}
!68 = !{!"llvm.loop.estimated_trip_count", i32 1048575}
!69 = !{!70, !70, i64 0}
!70 = !{!"0x5c7d4546dbd0", !50, i64 0}
!71 = !DILocation(line: 24, column: 21, scope: !39)
!72 = !{!73, !73, i64 0}
!73 = !{!"0x5c7d453d8270", !50, i64 0}
