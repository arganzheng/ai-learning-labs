set pagination off
set confirm off
set style enabled off
set trace-commands on
break total
run
backtrace
info args
next
next
next
print i
print s
print *p@4
break 6 if i == 3
continue
print p[i]
finish
