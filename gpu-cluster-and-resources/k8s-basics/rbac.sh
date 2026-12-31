#!/bin/bash
# Which identity does a Pod use, and what may it do: 200 for list, 403 for delete.
set -ex
cd "$(dirname "$0")"
kubectl create namespace ai-basics
kubectl -n ai-basics create deployment web --image=nginx --replicas=1
kubectl apply -f pod-reader.yaml
kubectl auth can-i list pods -n ai-basics --as=system:serviceaccount:ai-basics:pod-reader
kubectl auth can-i delete pods -n ai-basics --as=system:serviceaccount:ai-basics:pod-reader || true
kubectl apply -f who.yaml
kubectl -n ai-basics wait --for=condition=Ready pod/who --timeout=60s
kubectl -n ai-basics exec who -- sh -c '
  D=/var/run/secrets/kubernetes.io/serviceaccount
  U=https://kubernetes.default.svc/api/v1/namespaces/ai-basics/pods
  curl -s -o /dev/null -w "list:   %{http_code}\n" --cacert $D/ca.crt -H "Authorization: Bearer $(cat $D/token)" $U
  curl -s -o /dev/null -w "delete: %{http_code}\n" --cacert $D/ca.crt -H "Authorization: Bearer $(cat $D/token)" -X DELETE $U/web'
kubectl -n ai-basics exec who -- sh -c 'curl -s --cacert /var/run/secrets/kubernetes.io/serviceaccount/ca.crt -H "Authorization: Bearer $(cat /var/run/secrets/kubernetes.io/serviceaccount/token)" -X DELETE https://kubernetes.default.svc/api/v1/namespaces/ai-basics/pods/web'
