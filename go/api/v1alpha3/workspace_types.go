// Copyright 2026 The kagent Authors
// SPDX-License-Identifier: Apache-2.0

package v1alpha3

import corev1 "k8s.io/api/core/v1"

// WorkspaceSpec selects the initial files captured in the prepared runtime.
// An empty object selects an empty workspace.
type WorkspaceSpec struct {
	// Repositories selects the Git repositories to check out during preparation.
	// The first repository is checked out directly into /data/workspace.
	// Additional repositories require an explicit path and are checked out
	// beside it under /data. At most 8 repositories are supported. An empty
	// list leaves the workspace empty.
	// +listType=atomic
	// +kubebuilder:validation:MaxItems=8
	// +optional
	Repositories []GitWorkspaceSource `json:"repositories,omitempty"`
}

// GitWorkspaceSource prepares one repository. New instances reuse the prepared
// commit; resumes and forks preserve their saved files without fetching again.
// +kubebuilder:validation:AtMostOneOf=credentialRef;credentialProvider
type GitWorkspaceSource struct {
	// URL is an HTTPS repository URL without embedded credentials or a query.
	// +kubebuilder:validation:Pattern=`^https://[^[:space:]@?#]+$`
	// +kubebuilder:validation:MaxLength=2048
	// +required
	URL string `json:"url"`
	// Ref selects a full commit SHA (recommended), branch, or tag.
	// Branches and tags are resolved during preparation; moving them does not
	// update the prepared workspace automatically. Use a SHA for reproducibility.
	// +kubebuilder:validation:Pattern=`^[A-Za-z0-9][A-Za-z0-9._/-]*$`
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=256
	// +required
	Ref string `json:"ref"`
	// Path is the checkout directory relative to /data. It is required for
	// every repository after the first. The first repository is always checked
	// out at /data/workspace; omit Path or set it to "workspace". Paths must be
	// relative, must not contain "." or ".." segments, and must be unique and
	// non-nested.
	// +kubebuilder:validation:Pattern=`^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)*$`
	// +kubebuilder:validation:MaxLength=255
	// +optional
	Path string `json:"path,omitempty"`
	// CredentialRef selects a same-namespace Secret key containing the complete
	// Git HTTPS Authorization value. Only golden preparation receives this grant.
	// +kubebuilder:validation:XValidation:rule="has(self.name) && self.name != '' && self.key != '' && (!has(self.optional) || !self.optional)",message="credentialRef requires a Secret name and key and cannot be optional"
	// +optional
	CredentialRef *corev1.SecretKeySelector `json:"credentialRef,omitempty"`
	// CredentialProvider selects a credential of an external credential provider
	// that returns the complete Git HTTPS Authorization value. The provider
	// must be registered with the egress gateway. Only golden preparation receives this grant.
	// +optional
	CredentialProvider *EgressCredentialProvider `json:"credentialProvider,omitempty"`
}
